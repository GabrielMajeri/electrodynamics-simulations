"""Analytical and numerical physics invariants across energy, scaling, and beam optics."""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import eval_genlaguerre

from electrodynamics.analysis import (
    analyze_disk_effective_intensity,
    analyze_energy_transfer,
    build_energy_summary_dict,
    build_frequency_quadrature,
    check_regime_validity,
    compute_beam_transverse_intensity_normalized,
    compute_detector_spectral_energy,
    compute_detector_total_energy,
    compute_effective_a_rms,
    compute_effective_bandwidth,
    compute_electron_kinetic_energy,
    compute_electron_kinetic_energy_balance,
    compute_factorized_detector_energy,
    compute_hankel_diffraction,
    compute_incident_beam_energy,
    compute_incident_beam_energy_numerical,
    compute_incident_beam_fluence,
    compute_incident_beam_interception_fraction,
    compute_lg_encircled_energy_cdf,
    compute_lg_encircled_energy_xi,
    compute_lg_radial_envelope,
    compute_lg_ring_peaks_and_nulls,
    compute_longitudinal_coherence_factor,
    compute_longitudinal_form_factor,
    compute_paraxial_scaling,
    compute_pulse_energy_integral,
    compute_spectral_energy_flux,
    compute_thin_sheet_reflectivity,
    fit_cone_scaling_power_law,
    fit_nonlinear_a0_correction,
    format_disk_intensity_report,
    format_energy_transfer_report,
    format_regime_warnings,
    measure_radiation_cone,
)
from electrodynamics.constants import (
    ATOMIC_TIME_S,
    BOHR_RADIUS_M,
    ELEMENTARY_CHARGE_C,
    HARTREE_TO_EV,
    HARTREE_TO_JOULES,
    au_energy_to_ev,
    au_energy_to_joules,
    au_length_to_meters,
    au_time_to_seconds,
)
from electrodynamics.constants import ELECTRON_CHARGE as q
from electrodynamics.constants import ELECTRON_MASS as m_e
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.detectors import (
    DiskDetector,
    FixedPlacement,
    RectDetector,
    format_detector_placement_report,
    recommend_detector_placement,
)
from electrodynamics.dynamics import (
    LabTimeRK4,
    ProperTimeRK4,
    compute_coherent_detector_fields_multifreq,
    compute_doppler_shift_factor,
    compute_larmor_radiated_energy_step_source,
    compute_relativistic_reflection_parameters,
    compute_scattered_electric_and_magnetic_fields,
)
from electrodynamics.engine import (
    Detector2D,
    DetectorMultifreq,
    LarmorEnergy,
    LaserUnits,
    PointSpectrum,
    RunConfig,
    SimulationConfig,
    SimulationEngine,
    TimeGrid,
)
from electrodynamics.io import save_json
from electrodynamics.optics import (
    CosineSquaredPulse,
    FlatTopGaussianPulse,
    GaussianBeam,
    GaussianPulse,
    LaguerreGaussBeam,
    LaserPulse,
    PlaneWave,
    Polarizations,
)
from electrodynamics.targets import (
    AtRest,
    MonoenergeticBeam,
    Target,
    ThinSheetGeometry,
    to_position_four_vectors,
)
from tests.helpers import eval_orthonormal_lg_mode, make_lg_beam


def test_si_constants_and_unit_conversions() -> None:
    assert c == 137.036
    assert m_e == 1.0
    assert q == -1.0
    assert BOHR_RADIUS_M == pytest.approx(5.29177210544e-11, rel=1e-12)
    assert ATOMIC_TIME_S == pytest.approx(2.4188843265864e-17, rel=1e-12)
    assert HARTREE_TO_JOULES == pytest.approx(4.3597447222060e-18, rel=1e-12)
    assert ELEMENTARY_CHARGE_C == pytest.approx(1.602176634e-19, rel=1e-12)
    assert HARTREE_TO_JOULES / ELEMENTARY_CHARGE_C == pytest.approx(
        HARTREE_TO_EV, rel=1e-7
    )

    assert au_length_to_meters(2.5) == pytest.approx(2.5 * BOHR_RADIUS_M)
    assert au_time_to_seconds(4.0) == pytest.approx(4.0 * ATOMIC_TIME_S)
    assert au_energy_to_joules(3.0) == pytest.approx(3.0 * HARTREE_TO_JOULES)
    assert au_energy_to_ev(3.0) == pytest.approx(3.0 * HARTREE_TO_EV)


@pytest.mark.slow
def test_relativistic_doppler_and_multifreq_lienard_wiechert(jax_config) -> None:
    gamma = 5.0
    a_0 = 0.1
    doppler = compute_doppler_shift_factor(gamma, a_0=a_0)
    expected = ((gamma + np.sqrt(gamma**2 - 1.0)) ** 2) / (1.0 + a_0**2)
    np.testing.assert_allclose(doppler, expected, rtol=1e-12)
    np.testing.assert_allclose(
        compute_doppler_shift_factor(gamma, a_0=1.0),
        0.5 * compute_doppler_shift_factor(gamma, a_0=0.0),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        compute_doppler_shift_factor(1.0, a_0=1.0), 0.5, rtol=1e-12
    )
    theta_in = math.radians(30.0)
    np.testing.assert_allclose(
        compute_doppler_shift_factor(1.0, a_0=1.0, incidence_angle=theta_in),
        1.0 / (1.0 + math.cos(theta_in) ** 2),
        rtol=1e-12,
    )
    _, _, d0_oblique, _ = compute_relativistic_reflection_parameters(gamma, theta_in)
    np.testing.assert_allclose(
        compute_doppler_shift_factor(gamma, a_0=0.0, incidence_angle=theta_in),
        d0_oblique,
        rtol=1e-12,
    )

    # Chen et al. (2022) oblique flying-mirror kinematics (beta = 0.5, theta_in = 30 deg)
    gamma_chen = 1.0 / math.sqrt(1.0 - 0.5**2)
    _, theta_re_chen, doppler_chen, phi_chen = (
        compute_relativistic_reflection_parameters(gamma_chen, math.radians(30.0))
    )
    assert theta_re_chen == pytest.approx(0.1782, rel=3e-3)
    assert 0.8 / doppler_chen == pytest.approx(0.28355, rel=3e-3)
    assert phi_chen == pytest.approx(0.4046, rel=3e-3)

    # Constant-velocity drift subtraction cancels exactly to zero
    rng = np.random.default_rng(7)
    num_particles = 12
    origin_pos = jnp.asarray(
        np.column_stack(
            [np.zeros(num_particles), rng.normal(0.0, 5.0, size=(num_particles, 3))]
        )
    )
    pos = origin_pos + jnp.asarray(
        np.column_stack(
            [
                np.full(num_particles, 120.0),
                rng.normal(0.0, 1.5, size=(num_particles, 3)),
            ]
        )
    )
    gamma_p = 3.0
    beta_vec = rng.normal(0.0, 0.25, size=(num_particles, 3))
    beta_vec[:, 2] = -np.sqrt(
        max(0.0, 1.0 - 1.0 / gamma_p**2) - np.sum(beta_vec[:, :2] ** 2, axis=-1)
    )
    gamma_col = 1.0 / np.sqrt(1.0 - np.sum(beta_vec**2, axis=-1, keepdims=True))
    mom = jnp.asarray(
        np.concatenate([gamma_col * c, gamma_col * c * beta_vec], axis=-1)
    )
    init_mom = jnp.asarray(
        np.repeat(
            [[gamma_p * c, 0.0, 0.0, -np.sqrt(gamma_p**2 - 1.0) * c]],
            num_particles,
            axis=0,
        )
    )
    freqs = jnp.array([0.04, 0.057, 0.171, 0.24])

    def reference_fields(det_positions, is_lab_time, initial_momentum, second_order):
        def one_freq(w):
            def one_pix(dp):
                E, B = compute_scattered_electric_and_magnetic_fields(
                    w,
                    pos,
                    mom,
                    origin_pos,
                    dp,
                    include_second_order_terms=second_order,
                    is_lab_time=is_lab_time,
                    initial_momentum=initial_momentum,
                )
                return jnp.sum(E, axis=0), jnp.sum(B, axis=0)

            return jax.vmap(one_pix)(det_positions)

        E_fw, B_fw = jax.vmap(one_freq)(freqs)
        return jnp.swapaxes(E_fw, 0, 1), jnp.swapaxes(B_fw, 0, 1)

    for num_pix, batch_sz in ((5, 64), (70, 32), (17, None)):
        det_pos = jnp.asarray(
            np.column_stack(
                [rng.uniform(-80.0, 80.0, size=(num_pix, 2)), np.full(num_pix, -5000.0)]
            )
        )
        for is_lab in (True, False):
            for init_m in (None, init_mom):
                for second_order in (False, True):
                    E_fused, B_fused = compute_coherent_detector_fields_multifreq(
                        pos,
                        mom,
                        origin_pos,
                        det_pos,
                        freqs,
                        is_lab_time=is_lab,
                        initial_momentum=init_m,
                        include_second_order_terms=second_order,
                        pixel_batch_size=batch_sz,
                    )
                    E_ref, B_ref = reference_fields(
                        det_pos, is_lab, init_m, second_order
                    )
                    np.testing.assert_allclose(E_fused, E_ref, rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(B_fused, B_ref, rtol=1e-12, atol=1e-12)

    det_pos_const = jnp.array([[10.0, -20.0, -5000.0], [0.0, 5.0, -5000.0]])
    for is_lab in (True, False):
        E_zero, B_zero = compute_coherent_detector_fields_multifreq(
            pos,
            init_mom,
            origin_pos,
            det_pos_const,
            freqs,
            is_lab_time=is_lab,
            initial_momentum=init_mom,
        )
        np.testing.assert_allclose(E_zero, 0.0, atol=1e-15)
        np.testing.assert_allclose(B_zero, 0.0, atol=1e-15)


def test_spectral_energy_total_and_factorized_energy() -> None:
    quad = build_frequency_quadrature(
        omega_center=0.2, bandwidth_fraction=0.6, num_frequencies=16
    )
    assert quad.omega_min == pytest.approx(0.14)
    assert quad.omega_max == pytest.approx(0.26)
    assert np.sum(quad.weights) == pytest.approx(0.12, rel=1e-13)

    quad_explicit = build_frequency_quadrature(
        0.0, num_frequencies=12, omega_min=0.1, omega_max=0.3
    )
    assert quad_explicit.omega_center == pytest.approx(0.2)
    assert quad_explicit.bandwidth_fraction == pytest.approx(1.0)
    assert np.sum(quad_explicit.weights) == pytest.approx(0.2, rel=1e-13)

    with pytest.raises(ValueError):
        build_frequency_quadrature(0.2, bandwidth_fraction=2.0)
    with pytest.raises(ValueError):
        build_frequency_quadrature(0.2, omega_min=0.1)

    quad_fine = build_frequency_quadrature(
        omega_center=0.2, bandwidth_fraction=0.6, num_frequencies=33
    )
    disk = DiskDetector(
        radius=30.0, num_radial=40, num_azimuthal=48, radial_sampling="gauss-legendre"
    )
    grid = disk.build_grid(distance=1e6, direction=-1)
    x = grid.local_coords_2d[..., 0]
    y = grid.local_coords_2d[..., 1]
    u_mode = eval_orthonormal_lg_mode(x, y, waist=4.0, p=1, l=-1)

    sigma_w = 0.015
    S_omega = np.exp(-((quad_fine.frequencies - 0.2) ** 2) / (sigma_w**2))
    E_2d_single = np.zeros((*grid.grid_shape, 3), dtype=np.complex128)
    E_2d_single[..., 0] = u_mode
    B_2d_single = np.zeros_like(E_2d_single)
    B_2d_single[..., 1] = -u_mode

    flux_single = compute_spectral_energy_flux(
        E_2d_single, B_2d_single, normal_vector=(0.0, 0.0, -1.0)
    )
    np.testing.assert_allclose(flux_single, c * np.abs(u_mode) ** 2, rtol=1e-13)

    spec_res = compute_detector_spectral_energy(
        E_2d_single,
        B_2d_single,
        grid.area_weights_2d,
        normal_vector=(0.0, 0.0, -1.0),
        detector_positions=grid.local_coords_2d,
    )
    assert spec_res.dU_domega == pytest.approx(c, rel=1e-10)
    assert spec_res.relative_far_field_mismatch < 1e-8

    E_multi = E_2d_single[:, :, None, :] * S_omega[None, None, :, None]
    B_multi = B_2d_single[:, :, None, :] * S_omega[None, None, :, None]
    total_res = compute_detector_total_energy(
        E_multi,
        B_multi,
        grid.area_weights_2d,
        quad_fine.weights,
        normal_vector=(0.0, 0.0, -1.0),
        detector_positions=grid.local_coords_2d,
    )
    expected_bw = sigma_w * math.sqrt(math.pi / 2.0)
    expected_total = c * expected_bw
    assert total_res.total_energy_au == pytest.approx(expected_total, rel=1e-8)
    assert total_res.total_energy_joules == pytest.approx(
        au_energy_to_joules(total_res.total_energy_au)
    )
    assert total_res.total_energy_ev == pytest.approx(
        au_energy_to_ev(total_res.total_energy_au)
    )
    assert total_res.relative_far_field_mismatch < 1e-8
    assert np.sum(total_res.fluence_per_pixel * grid.area_weights_2d) == pytest.approx(
        total_res.total_energy_au, rel=1e-12
    )
    assert np.sum(total_res.spectrum_dU_domega * quad_fine.weights) == pytest.approx(
        total_res.total_energy_au, rel=1e-12
    )

    spec_E = np.zeros((quad_fine.frequencies.size, 3), dtype=np.complex128)
    spec_E[:, 0] = S_omega
    assert compute_effective_bandwidth(
        quad_fine.frequencies,
        spec_E,
        reference_frequency=0.2,
        frequency_weights=quad_fine.weights,
    ) == pytest.approx(expected_bw, rel=1e-8)

    fact_res = compute_factorized_detector_energy(
        E_2d_single,
        B_2d_single,
        grid.area_weights_2d,
        quad_fine.frequencies,
        spec_E,
        reference_frequency=0.2,
        normal_vector=(0.0, 0.0, -1.0),
        spectrum_frequency_weights=quad_fine.weights,
    )
    assert fact_res.total_energy_au == pytest.approx(
        total_res.total_energy_au, rel=1e-8
    )


@pytest.mark.slow
def test_incident_beam_energy_analytical_vs_numerical(jax_config) -> None:
    u = LaserUnits.ti_sapphire()
    a_0 = 0.05
    w_0 = 8.0 * u.lambda_0
    tau_0 = 4.0 * u.T_0

    pulses = (
        GaussianPulse(phi_0=0.0, tau_0=tau_0),
        CosineSquaredPulse(phi_0=0.0, tau_0=tau_0),
        FlatTopGaussianPulse(phi_0=0.0, tau_0=tau_0, peak_duration_periods=2),
    )

    gauss_lin = GaussianBeam.from_a0(u.omega_0, a_0, Polarizations.LINEAR_X.value, w_0)
    gauss_circ = GaussianBeam.from_a0(
        u.omega_0, a_0, Polarizations.RIGHT_CIRCULAR.value, w_0
    )
    lg_00 = LaguerreGaussBeam.from_a0(
        u.omega_0, a_0, Polarizations.LINEAR_X.value, w_0, 0, 0
    )
    lg_01 = LaguerreGaussBeam.from_a0(
        u.omega_0, a_0, Polarizations.RIGHT_CIRCULAR.value, w_0, 0, 1
    )
    lg_1m2 = LaguerreGaussBeam.from_a0(
        u.omega_0, a_0, Polarizations.LINEAR_X.value, w_0, 1, -2
    )

    for pulse in pulses:
        u_gauss = compute_incident_beam_energy(gauss_lin, pulse)
        u_lg00 = compute_incident_beam_energy(lg_00, pulse)
        assert u_lg00 == pytest.approx(2.0 * u_gauss, rel=1e-12)

        for beam in (gauss_lin, gauss_circ, lg_00, lg_01, lg_1m2):
            u_ana = compute_incident_beam_energy(beam, pulse)
            u_num = compute_incident_beam_energy_numerical(beam, pulse)
            assert u_num == pytest.approx(u_ana, rel=1e-4)

    plane = PlaneWave.from_a0(u.omega_0, a_0, Polarizations.LINEAR_X.value)
    r_ap = 3.0 * u.lambda_0
    cos_pulse = CosineSquaredPulse(phi_0=0.0, tau_0=tau_0)
    assert compute_pulse_energy_integral(cos_pulse) == pytest.approx(0.75 * tau_0)
    assert compute_incident_beam_fluence(plane, cos_pulse) == pytest.approx(
        (c / (8.0 * math.pi)) * (plane.amplitude**2) * 0.75 * tau_0
    )
    with pytest.raises(ValueError):
        compute_incident_beam_energy(plane, cos_pulse)

    for theta_in in (0.0, math.pi / 6.0):
        u_plane_ana = compute_incident_beam_energy(
            plane, cos_pulse, aperture_radius=r_ap, incidence_angle=theta_in
        )
        u_plane_num = compute_incident_beam_energy_numerical(
            plane, cos_pulse, aperture_radius=r_ap, incidence_angle=theta_in
        )
        assert u_plane_num == pytest.approx(u_plane_ana, rel=2e-4)

    z_test = 2.0 * u.lambda_0
    u_oblique_ana = compute_incident_beam_energy(
        lg_01, cos_pulse, incidence_angle=math.pi / 6.0
    )
    u_oblique_num = compute_incident_beam_energy_numerical(
        lg_01, cos_pulse, z_plane=z_test, incidence_angle=math.pi / 6.0
    )
    assert u_oblique_num == pytest.approx(u_oblique_ana, rel=2e-4)

    r_clip = 0.9 * w_0
    for theta_in in (0.0, math.pi / 6.0):
        u_clip_ana = compute_incident_beam_energy(
            lg_01,
            cos_pulse,
            aperture_radius=r_clip,
            z_plane=z_test,
            incidence_angle=theta_in,
        )
        u_clip_num = compute_incident_beam_energy_numerical(
            lg_01,
            cos_pulse,
            aperture_radius=r_clip,
            z_plane=z_test,
            incidence_angle=theta_in,
        )
        assert u_clip_num == pytest.approx(u_clip_ana, rel=5e-4)

    assert compute_incident_beam_interception_fraction(
        lg_1m2, aperture_radius=100.0 * w_0
    ) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.slow
def test_single_electron_thomson_energy_conservation(jax_config) -> None:
    rng = np.random.default_rng(0)
    mom_rest = AtRest().sample_momenta_4d(2, rng)
    assert compute_electron_kinetic_energy(mom_rest) == pytest.approx(0.0, abs=1e-12)

    gamma_rel = 5.0
    mom_rel = MonoenergeticBeam(gamma=gamma_rel).sample_momenta_4d(2, rng)
    expected_ke = 2.0 * (gamma_rel - 1.0) * m_e * (c**2)
    assert compute_electron_kinetic_energy(mom_rel) == pytest.approx(
        expected_ke, rel=1e-12
    )
    ke_bal = compute_electron_kinetic_energy_balance(mom_rest, mom_rel)
    assert ke_bal.delta_au == pytest.approx(expected_ke, rel=1e-12)
    assert ke_bal.mean_final_gamma == pytest.approx(gamma_rel, rel=1e-12)

    u = LaserUnits.ti_sapphire()
    a_0 = 1e-3
    tau_0 = 6.0 * u.T_0
    laser = PlaneWave.from_a0(u.omega_0, a_0, Polarizations.LINEAR_X.value)
    pulse = CosineSquaredPulse(phi_0=tau_0, tau_0=tau_0)
    field_source = LaserPulse(beam=laser, envelope=pulse)

    dt = u.T_0 / 60.0
    num_steps = round((2.0 * tau_0) / dt)
    stepper = LabTimeRK4()

    pos0 = jnp.asarray(to_position_four_vectors(np.array([[0.0, 0.0, 0.0]])))
    mom0 = jnp.asarray(mom_rest[:1])

    def scan_step(carry, _):
        pos, mom, u_larm = carry
        new_pos, new_mom = stepper.step(pos, mom, dt, field_source)
        d_larm = compute_larmor_radiated_energy_step_source(
            new_pos, new_mom, dt, field_source, is_lab_time=True
        )
        return (new_pos, new_mom, u_larm + d_larm), (new_pos[0], new_mom[0])

    (_, _, u_larmor_step), (pos_hist, mom_hist) = jax.lax.scan(
        scan_step,
        (pos0, mom0, jnp.zeros((1,), dtype=jnp.float64)),
        None,
        length=num_steps,
    )
    sigma_thomson = (8.0 * math.pi / 3.0) * (((q**2) / (m_e * c**2)) ** 2)
    f_inc = compute_incident_beam_fluence(laser, pulse)
    u_thomson_theory = sigma_thomson * f_inc
    assert float(u_larmor_step[0]) == pytest.approx(u_thomson_theory, rel=5e-3)

    quad = build_frequency_quadrature(
        omega_center=u.omega_0, bandwidth_fraction=1.2, num_frequencies=40
    )
    origin_rep = jnp.repeat(pos0, num_steps, axis=0)
    freqs_jnp = jnp.asarray(quad.frequencies)

    r_det = 2000.0 * u.lambda_0
    disk = DiskDetector(
        radius=2.0 * r_det,
        num_radial=32,
        num_azimuthal=48,
        radial_sampling="gauss-legendre",
    )
    grid = disk.build_grid(distance=r_det, direction=-1)
    E_disk, B_disk = compute_coherent_detector_fields_multifreq(
        pos_hist,
        mom_hist,
        origin_rep,
        jnp.asarray(grid.lab_positions_flat),
        freqs_jnp,
        is_lab_time=True,
        initial_momentum=jnp.repeat(mom0, num_steps, axis=0),
    )
    disk_energy = compute_detector_total_energy(
        np.asarray(E_disk) * dt,
        np.asarray(B_disk) * dt,
        grid.area_weights_2d.reshape(-1),
        quad.weights,
        normal_vector=grid.normal_lab,
        detector_positions=grid.lab_positions_flat,
    )
    cos_t = math.cos(math.atan(2.0))
    dipole_frac = 0.5 - (3.0 / 8.0) * cos_t - (1.0 / 8.0) * (cos_t**3)
    assert disk_energy.relative_far_field_mismatch < 1e-3
    assert disk_energy.total_energy_au == pytest.approx(
        dipole_frac * float(u_larmor_step[0]), rel=1e-2
    )

    # Full 4*pi spherical shell Parseval check
    n_mu, n_phi = 24, 36
    mu, w_mu = np.polynomial.legendre.leggauss(n_mu)
    sin_theta = np.sqrt(1.0 - mu**2)
    phi = (2.0 * math.pi * np.arange(n_phi, dtype=np.float64)) / n_phi
    normals_sphere = np.stack(
        [
            sin_theta[:, None] * np.cos(phi)[None, :],
            sin_theta[:, None] * np.sin(phi)[None, :],
            np.broadcast_to(mu[:, None], (n_mu, n_phi)),
        ],
        axis=-1,
    ).reshape(-1, 3)
    pos_sphere = r_det * normals_sphere
    area_sphere = np.broadcast_to(
        (r_det**2) * w_mu[:, None] * ((2.0 * math.pi) / n_phi), (n_mu, n_phi)
    ).reshape(-1)
    E_sph, B_sph = compute_coherent_detector_fields_multifreq(
        pos_hist,
        mom_hist,
        origin_rep,
        jnp.asarray(pos_sphere),
        freqs_jnp,
        is_lab_time=True,
        initial_momentum=jnp.repeat(mom0, num_steps, axis=0),
    )
    sphere_energy = compute_detector_total_energy(
        np.asarray(E_sph) * dt,
        np.asarray(B_sph) * dt,
        area_sphere,
        quad.weights,
        normal_vector=normals_sphere,
        detector_positions=pos_sphere,
    )
    assert sphere_energy.total_energy_au == pytest.approx(
        float(u_larmor_step[0]), rel=1e-2
    )

    # Relativistic (gamma = 2) Larmor benchmark in both LabTimeRK4 and ProperTimeRK4
    gamma_e = 2.0
    beta_e = math.sqrt(1.0 - 1.0 / gamma_e**2)
    t_coll = (tau_0 + 0.5 * u.T_0) / (1.0 + beta_e)
    src_rel = LaserPulse(
        beam=laser, envelope=CosineSquaredPulse(phi_0=t_coll, tau_0=tau_0)
    )
    pos_rel0 = jnp.asarray(
        to_position_four_vectors(np.array([[0.0, 0.0, beta_e * c * t_coll]]))
    )
    mom_rel0 = jnp.asarray(MonoenergeticBeam(gamma=gamma_e).sample_momenta_4d(1, rng))

    dt_rel = u.T_0 / (60.0 * (1.0 + beta_e))
    num_steps_rel = round((2.0 * t_coll) / dt_rel)
    _, _, u_rel_lab = jax.lax.scan(
        lambda carry, _: (
            (
                *LabTimeRK4().step(carry[0], carry[1], dt_rel, src_rel),
                carry[2]
                + compute_larmor_radiated_energy_step_source(
                    carry[0], carry[1], dt_rel, src_rel, is_lab_time=True
                ),
            ),
            None,
        ),
        (pos_rel0, mom_rel0, jnp.zeros((1,), dtype=jnp.float64)),
        None,
        length=num_steps_rel,
    )[0]
    dtau = dt_rel / gamma_e
    _, _, u_rel_prop = jax.lax.scan(
        lambda carry, _: (
            (
                *ProperTimeRK4().step(carry[0], carry[1], dtau, src_rel),
                carry[2]
                + compute_larmor_radiated_energy_step_source(
                    carry[0], carry[1], dtau, src_rel, is_lab_time=False
                ),
            ),
            None,
        ),
        (pos_rel0, mom_rel0, jnp.zeros((1,), dtype=jnp.float64)),
        None,
        length=num_steps_rel,
    )[0]
    u_rel_theory = (gamma_e**2) * (1.0 + beta_e) * sigma_thomson * f_inc
    assert float(u_rel_lab[0]) == pytest.approx(u_rel_theory, rel=1e-2)
    assert float(u_rel_prop[0]) == pytest.approx(u_rel_theory, rel=1e-2)


@pytest.mark.slow
def test_flying_mirror_multi_electron_energy_and_analysis(
    jax_config, tmp_path: Path
) -> None:
    u = LaserUnits.ti_sapphire()
    w_0 = 5.0 * u.lambda_0
    laser = make_lg_beam(p=0, l=1, a_0=0.01, waist_lambda=5.0, omega=u.omega_0)
    beta = 0.5
    gamma = 1.0 / math.sqrt(1.0 - beta**2)
    _, _, doppler_factor, _ = compute_relativistic_reflection_parameters(gamma, 0.0)
    assert doppler_factor == pytest.approx(3.0, rel=1e-12)
    omega_1 = doppler_factor * u.omega_0
    lambda_1 = u.lambda_0 / doppler_factor

    tau_0 = 6.0 * u.T_0
    t_coll = (tau_0 + 1.5 * u.T_0) / (1.0 + beta)
    pulse = CosineSquaredPulse(phi_0=t_coll, tau_0=tau_0)
    sheet_radius = 10.0 * u.lambda_0
    num_electrons = 1024

    z_r1 = (math.pi * w_0**2) / lambda_1
    r_det = 20.0 * z_r1
    w_1_det = w_0 * math.sqrt(1.0 + (r_det / z_r1) ** 2)
    disk = DiskDetector(
        radius=3.5 * w_1_det,
        num_radial=12,
        num_azimuthal=16,
        radial_sampling="gauss-legendre",
    )
    placement = FixedPlacement(
        geometry=disk, distance=r_det, reflection_angle=0.0, direction=-1
    )
    ring_offset = w_1_det / math.sqrt(2.0)

    cfg = SimulationConfig(
        name="test_fm_energy",
        fields=LaserPulse(beam=laser, envelope=pulse),
        target=Target(
            geometry=ThinSheetGeometry(
                radius=sheet_radius,
                num_particles=num_electrons,
                z_center=beta * c * t_coll,
                sampling="polar-grid",
            ),
            momentum=MonoenergeticBeam(gamma=gamma),
        ),
        stepper=LabTimeRK4(),
        time=TimeGrid(start_time=0.0, end_time=2.0 * t_coll, time_step=u.T_0 / 40.0),
        observables=(
            Detector2D(placement=placement, frequency=omega_1),
            DetectorMultifreq(
                placement=placement,
                central_frequency=omega_1,
                bandwidth_fraction=0.8,
                num_frequencies=16,
            ),
            PointSpectrum(
                position=(ring_offset, 0.0, -r_det),
                central_frequency=omega_1,
                window_fraction=0.8,
                num_frequencies=65,
            ),
            LarmorEnergy(),
        ),
        run=RunConfig(batch_size=1024, seed=42, physical_electrons=1.0e8),
    )
    res = SimulationEngine.run(cfg, save=False)

    esum = res.energy_summary
    assert esum is not None
    assert esum["detector_total_energy"]["relative_far_field_mismatch"] < 1e-4
    eta = esum["energy_transfer_analysis"]
    theory = compute_thin_sheet_reflectivity(
        num_electrons=num_electrons,
        sheet_radius=sheet_radius,
        gamma=gamma,
        laser_frequency=u.omega_0,
        incident_energy_au=eta.incident_energy_au,
        doppler_factor=doppler_factor,
        simulated_detector_energy_au=eta.detector_energy_au,
    )
    assert eta.detector_energy_au == pytest.approx(
        theory.weak_theory_energy_au, rel=2e-2
    )
    assert eta.detector_energy_factorized_au == pytest.approx(
        eta.detector_energy_au, rel=2e-2
    )

    grid = disk.build_grid(distance=r_det, direction=-1)
    mf_out = res.observables["detector_multifreq"]
    det_out = res.observables["detector_2d"]
    spec_out = res.observables["spectrum"]
    total_energy = compute_detector_total_energy(
        mf_out["electric_field"],
        mf_out["magnetic_field"],
        grid.area_weights_2d,
        mf_out["frequency_weights"],
        normal_vector=grid.normal_local,
        detector_positions=grid.local_coords_2d,
    )
    fact_energy = compute_factorized_detector_energy(
        det_out["electric_field"],
        det_out["magnetic_field"],
        grid.area_weights_2d,
        spec_out["frequencies"],
        spec_out["electric_field"],
        reference_frequency=omega_1,
        normal_vector=grid.normal_local,
    )
    spec_summary = compute_detector_spectral_energy(
        det_out["electric_field"],
        det_out["magnetic_field"],
        grid.area_weights_2d,
        normal_vector=grid.normal_local,
    )
    ke_balance = compute_electron_kinetic_energy_balance(
        res.initial_momenta, res.final_momenta
    )
    analysis_by_count = analyze_energy_transfer(
        detector_energy_au=total_energy.total_energy_au,
        incident_energy_au=eta.incident_energy_au,
        doppler_factor=doppler_factor,
        num_electrons=num_electrons,
        detector_energy_factorized_au=fact_energy.total_energy_au,
        larmor_energy_au=float(res.observables["larmor"]["total_energy"]),
        electron_kinetic_energy=ke_balance,
        sheet_radius=sheet_radius,
        gamma=gamma,
        laser_frequency=u.omega_0,
        physical_num_electrons=1.0e8,
    )
    assert analysis_by_count.laser_energy_share_per_photon == pytest.approx(1.0 / 3.0)
    assert analysis_by_count.electron_energy_share_per_photon == pytest.approx(
        2.0 / 3.0
    )
    assert analysis_by_count.physical_extrapolation is not None
    assert analysis_by_count.physical_extrapolation.test_particle_regime_valid is True

    with pytest.raises(ValueError):
        analyze_energy_transfer(
            total_energy.total_energy_au,
            eta.incident_energy_au,
            doppler_factor,
            num_electrons,
            physical_num_electrons=1e6,
            physical_bunch_charge_pc=1.0,
        )

    summary_dict = build_energy_summary_dict(
        analysis_by_count,
        detector_spectral_energy=spec_summary,
        detector_total_energy=total_energy,
        factorized_detector_energy=fact_energy,
        energy_method="multifreq-quadrature",
    )
    summary_path = tmp_path / "energy_summary.json"
    save_json(summary_path, summary_dict)
    text_json = summary_path.read_text()
    assert "spectral_energy_flux" not in text_json
    assert "fluence_per_pixel" not in text_json

    report = format_energy_transfer_report(
        analysis_by_count,
        detector_spectral_energy=spec_summary,
        detector_total_energy=total_energy,
        factorized_detector_energy=fact_energy,
    )
    assert "Detector energy (exact multi-freq)" in report
    assert "Thin-sheet theory" in report


@pytest.mark.slow
def test_paraxial_cdf_hankel_cone_and_placement(jax_config) -> None:
    u = LaserUnits.ti_sapphire()
    w_0 = 5.0 * u.lambda_0
    laser_00 = make_lg_beam(p=0, l=0, a_0=0.01, waist_lambda=5.0, omega=u.omega_0)
    parax_00 = compute_paraxial_scaling(laser_00, gamma=2.0)

    eta_1e2 = 1.0 - math.exp(-2.0)
    assert compute_lg_encircled_energy_xi(eta_1e2, p=0, l=0) == pytest.approx(
        2.0, rel=1e-12
    )
    assert parax_00.half_angle_for_containment(eta_1e2) == pytest.approx(
        parax_00.theta_0, rel=1e-12
    )

    for p, l in [(0, 0), (0, 1), (1, 1), (2, 2)]:
        for eta in (0.5, 0.9, 0.99):
            xi_eta = compute_lg_encircled_energy_xi(eta, p=p, l=l)
            assert compute_lg_encircled_energy_cdf(xi_eta, p=p, l=l) == pytest.approx(
                eta, abs=1e-10
            )
            r_eta = w_0 * math.sqrt(0.5 * xi_eta)
            disk = DiskDetector(
                radius=r_eta,
                num_radial=48,
                num_azimuthal=16,
                radial_sampling="gauss-legendre",
            )
            grid = disk.build_grid(distance=100.0 * w_0, direction=-1)
            r_grid = np.hypot(
                grid.local_coords_2d[:, :, 0], grid.local_coords_2d[:, :, 1]
            )
            u_rad = compute_lg_radial_envelope(r_grid, w_0, p=p, l=l, is_lg=True)
            power_captured = float(np.sum(grid.area_weights_2d * np.square(u_rad))) / (
                math.pi * w_0**2
            )
            assert power_captured == pytest.approx(eta, abs=1e-7)

    assert compute_effective_a_rms(0.4, p=0, l=0, is_lg=False) == pytest.approx(
        0.4 / math.sqrt(2.0), rel=1e-12
    )
    assert compute_effective_a_rms(0.4, p=0, l=0, is_lg=True) == pytest.approx(
        0.4, rel=1e-12
    )
    assert compute_effective_a_rms(0.4, p=0, l=1, is_lg=True) == pytest.approx(
        0.4 * math.exp(-0.5), rel=1e-12
    )
    assert compute_effective_a_rms(
        0.4, p=0, l=0, is_lg=True, mode="intensity-weighted"
    ) == pytest.approx(0.4 / math.sqrt(2.0), rel=1e-8)

    _, _, d_lin, _ = compute_relativistic_reflection_parameters(2.5, 0.0)
    l_z_null = u.lambda_0 / (1.0 + d_lin)
    assert float(
        compute_longitudinal_form_factor(0.0, u.lambda_0, 2.5, 0.0)
    ) == pytest.approx(1.0, abs=1e-12)
    assert float(
        compute_longitudinal_form_factor(0.0, u.lambda_0, 2.5, l_z_null)
    ) == pytest.approx(0.0, abs=1e-12)
    assert (
        float(
            compute_longitudinal_coherence_factor(
                0.0, u.lambda_0, 2.5, l_z_null, num_electrons=100
            )
        )
        >= 0.01
    )

    # Hankel unclipped vs analytical, clipped Airy broadening, high-a0 nonlinear curvature
    w_big = 15.0 * u.lambda_0
    for p, l in [(0, 0), (0, 1), (1, 1)]:
        l_beam = make_lg_beam(p=p, l=l, a_0=1e-4, waist_lambda=15.0, omega=u.omega_0)
        parax = compute_paraxial_scaling(l_beam, gamma=5.0)
        hankel = compute_hankel_diffraction(
            l_beam,
            5.0,
            bunch_radius=5.0 * w_big,
            include_nonlinear_phase=False,
            include_relativistic_envelope=True,
        )
        xi = 2.0 * np.square(hankel.angles_rad / parax.theta_0)
        vortex = np.power(xi, 0.5 * abs(l)) if l != 0 else np.ones_like(xi)
        u_exact = vortex * np.exp(-0.5 * xi) * eval_genlaguerre(p, abs(l), xi)
        u_exact_norm = np.abs(u_exact) / float(np.max(np.abs(u_exact)))
        u_hankel_norm = np.abs(hankel.field_amplitude) / float(
            np.max(np.abs(hankel.field_amplitude))
        )
        assert float(np.max(np.abs(u_hankel_norm - u_exact_norm))) < 1e-4
        assert hankel.encircled_half_angles[0.9] == pytest.approx(
            parax.encircled_half_angles[0.9], rel=2e-3
        )

    h_clip = compute_hankel_diffraction(
        make_lg_beam(p=0, l=0, a_0=1e-4, waist_lambda=15.0),
        5.0,
        bunch_radius=0.6 * w_big,
        include_nonlinear_phase=False,
    )
    assert (
        h_clip.encircled_half_angles[0.9]
        > 1.3
        * compute_paraxial_scaling(
            make_lg_beam(p=0, l=0, a_0=1e-4, waist_lambda=15.0), 5.0
        ).encircled_half_angles[0.9]
    )
    assert len(h_clip.airy_peak_angles) >= 2

    pulse_nl = CosineSquaredPulse(phi_0=6.0 * u.T_0, tau_0=6.0 * u.T_0)
    l_nl = make_lg_beam(p=0, l=0, a_0=0.8, waist_lambda=5.0)
    h_lin = compute_hankel_diffraction(
        l_nl,
        2.0,
        15.0 * u.lambda_0,
        pulse_parameters=pulse_nl,
        include_nonlinear_phase=False,
    )
    h_nl = compute_hankel_diffraction(
        l_nl,
        2.0,
        15.0 * u.lambda_0,
        pulse_parameters=pulse_nl,
        include_nonlinear_phase=True,
    )
    assert h_nl.peak_nonlinear_phase_rad > 1.0
    assert h_nl.encircled_half_angles[0.9] > h_lin.encircled_half_angles[0.9]

    # Measure radiation cone + detector placement + SimulationEngine containment check
    l_fm = make_lg_beam(p=0, l=1, a_0=0.01, waist_lambda=5.0, omega=u.omega_0)
    beta = 0.5
    gamma = 1.0 / math.sqrt(1.0 - beta**2)
    tau_0 = 6.0 * u.T_0
    t_coll = (tau_0 + 1.5 * u.T_0) / (1.0 + beta)
    pulse_fm = CosineSquaredPulse(phi_0=t_coll, tau_0=tau_0)
    rec = recommend_detector_placement(
        l_fm,
        gamma,
        bunch_radius=2.0 * w_0,
        pulse_parameters=pulse_fm,
        min_rayleighs=12.0,
    )
    assert "FAR-FIELD" in format_detector_placement_report(rec)

    rec_near = recommend_detector_placement(
        l_fm,
        gamma,
        bunch_radius=2.0 * w_0,
        pulse_parameters=pulse_fm,
        fixed_distance_m=0.1 * rec.min_far_field_distance_au * BOHR_RADIUS_M,
        detector_shape="rect",
    )
    assert not rec_near.is_far_field
    assert isinstance(rec_near.detector_parameters, RectDetector)

    sim_det = DiskDetector(
        radius=rec.aperture_radius_au,
        num_radial=16,
        num_azimuthal=24,
        radial_sampling="gauss-legendre",
    )
    sim_cfg = SimulationConfig(
        name="test_cone_fm",
        fields=LaserPulse(beam=l_fm, envelope=pulse_fm),
        target=Target(
            geometry=ThinSheetGeometry(
                radius=2.0 * w_0,
                num_particles=512,
                z_center=beta * c * t_coll,
                sampling="polar-grid",
            ),
            momentum=MonoenergeticBeam(gamma=gamma),
        ),
        stepper=LabTimeRK4(),
        time=TimeGrid(start_time=0.0, end_time=2.0 * t_coll, time_step=u.T_0 / 40.0),
        observables=(
            Detector2D(
                placement=FixedPlacement(
                    geometry=sim_det, distance=rec.distance_au, reflection_angle=0.0
                ),
                frequency=rec.paraxial.omega_1,
            ),
        ),
        run=RunConfig(batch_size=512, seed=42),
    )
    sim_res = SimulationEngine.run(sim_cfg, save=False)
    cone = measure_radiation_cone(
        sim_det.build_grid(distance=rec.distance_au, direction=-1),
        sim_res.observables["detector_2d"]["electric_field"],
        rec.paraxial.omega_1,
        magnetic_field=sim_res.observables["detector_2d"]["magnetic_field"],
        radial_index=0,
        azimuthal_index=1,
    )
    assert cone.theta_d4sigma == pytest.approx(rec.paraxial.theta_d4sigma, rel=0.05)
    assert cone.encircled_half_angles[0.9] == pytest.approx(
        rec.paraxial.encircled_half_angles[0.9], rel=0.05
    )


def test_power_law_fit_regime_checks_and_effective_intensity() -> None:
    # Power-law and nonlinear a0 regression
    records = [
        {
            "gamma": g,
            "w0_lambda": w,
            "mode_factor": math.sqrt(m),
            "theta_90_sim": 2.5 * (g**-2.0) * (w**-1.0) * (m**0.5),
        }
        for g in (1.5, 2.0, 3.0)
        for w in (3.0, 6.0)
        for m in (1.0, 4.0)
    ]
    fit = fit_cone_scaling_power_law(
        records,
        target_key="theta_90_sim",
        feature_keys=("gamma", "w0_lambda", "mode_factor"),
    )
    assert fit.exponents["gamma"] == pytest.approx(-2.0, abs=1e-10)
    assert fit.exponents["w0_lambda"] == pytest.approx(-1.0, abs=1e-10)
    assert fit.exponents["mode_factor"] == pytest.approx(1.0, abs=1e-10)

    a0_vals = np.array([0.05, 0.2, 0.5, 0.8])
    th0, c_a, r2 = fit_nonlinear_a0_correction(
        a0_vals, 4.0 * (1.0 + 0.75 * np.square(a0_vals))
    )
    assert th0 == pytest.approx(4.0, rel=1e-10)
    assert c_a == pytest.approx(0.75, rel=1e-10)
    assert r2 == pytest.approx(1.0, abs=1e-12)

    # Regime validity checks
    u = LaserUnits.ti_sapphire()
    pulse = CosineSquaredPulse(phi_0=6.0 * u.T_0, tau_0=6.0 * u.T_0)
    parax_clean = compute_paraxial_scaling(
        make_lg_beam(p=0, l=1, a_0=0.05, waist_lambda=5.0), gamma=2.0
    )
    clean_rep = check_regime_validity(
        parax_clean,
        pulse_parameters=pulse,
        bunch_radius=12.5 * u.lambda_0,
        num_electrons=512,
        steps_per_period=100,
        detector_distance=15.0 * parax_clean.rayleigh_range_1,
    )
    assert not clean_rep.has_warnings
    assert "all physical and numerical checks passed" in format_regime_warnings(
        clean_rep
    )

    rev_rep = check_regime_validity(
        make_lg_beam(p=0, l=1, a_0=10.0, waist_lambda=5.0),
        gamma=2.0,
        pulse_parameters=pulse,
    )
    assert rev_rep.has_critical
    assert "mirror_reversal" in rev_rep.codes

    qed_rep = check_regime_validity(
        make_lg_beam(p=0, l=0, a_0=25.0, waist_lambda=10.0),
        gamma=500.0,
        pulse_parameters=pulse,
        steps_per_period=100,
    )
    assert {
        "quantum_qed",
        "radiation_reaction",
        "nonlinear_harmonics",
        "rk4_timestep",
    }.issubset(qed_rep.codes)

    # Effective disk intensity ring peaks/nulls & continuum invariants
    peaks_22, nulls_22 = compute_lg_ring_peaks_and_nulls(10.0, p=2, l=-2, is_lg=True)
    np.testing.assert_allclose(
        nulls_22, [0.0, 10.0, 10.0 * math.sqrt(3.0)], rtol=1e-12, atol=1e-12
    )
    assert len(peaks_22) == 3

    beam = make_lg_beam(
        p=2,
        l=-2,
        a_0=0.2,
        waist_lambda=25.0,
        polarization=Polarizations.RIGHT_CIRCULAR.value,
    )
    peaks_b, nulls_b = compute_lg_ring_peaks_and_nulls(beam.waist_radius, p=2, l=-2)
    null_vals = compute_beam_transverse_intensity_normalized(
        beam, nulls_b, np.zeros_like(nulls_b), 0.0
    )
    np.testing.assert_allclose(null_vals, 0.0, atol=1e-14)
    assert len(peaks_b) == 3

    disk_radius = 2.5 * beam.waist_radius
    eff = analyze_disk_effective_intensity(
        beam,
        disk_radius=disk_radius,
        a_0=0.2,
        num_electrons=40_000,
        sampling_method="random",
        seed=123,
        grid_size=64,
    )
    expected_mean_i0 = (
        eff.interception_fraction * (beam.waist_radius / disk_radius) ** 2
    )
    assert eff.exact_mean_rel * eff.peak_intensity_norm_i0 == pytest.approx(
        expected_mean_i0, rel=5e-4
    )
    assert eff.mean_rel == pytest.approx(eff.exact_mean_rel, abs=0.008)
    assert eff.frac_below_010 == pytest.approx(eff.exact_frac_below_010, abs=0.01)
    assert sum(r.electron_fraction for r in eff.ring_breakdown) == pytest.approx(
        1.0, abs=1e-12
    )
    assert "LG(p=2, l=-2)" in format_disk_intensity_report(eff)
