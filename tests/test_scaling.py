import json
import math
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.special import eval_genlaguerre

matplotlib.use("Agg")

from electrodynamics.beams import (
    GaussianBeamParameters,
    LaguerreGaussBeamParameters,
)
from electrodynamics.constants import (
    BOHR_RADIUS_M,
    DEFAULT_LASER_FREQUENCY,
)
from electrodynamics.constants import (
    ELECTRON_CHARGE as q,
)
from electrodynamics.constants import (
    ELECTRON_MASS as m_e,
)
from electrodynamics.constants import (
    SPEED_OF_LIGHT as c,
)
from electrodynamics.detector import (
    DetectorParameters,
    DiskDetectorParameters,
    build_detector_grid,
)
from electrodynamics.energy import (
    build_frequency_quadrature,
    compute_detector_total_energy,
    compute_incident_beam_energy,
    compute_thin_sheet_reflectivity,
)
from electrodynamics.fields import (
    compute_coherent_detector_fields_multifreq,
    compute_relativistic_reflection_parameters,
)
from electrodynamics.initial_conditions import (
    generate_initial_particle_momenta_moving_towards_laser,
    generate_initial_positions_on_thin_sheet,
    to_position_four_vectors,
)
from electrodynamics.integrate import integration_step_rk4_lab_time
from electrodynamics.plotting import (
    build_plot_style,
    plot_cone_radial_cross_section,
    plot_detector_placement_nomogram,
    plot_radiation_scaling_sweep,
)
from electrodynamics.polarization import Polarizations
from electrodynamics.pulse import CosineSquaredPulseParameters
from electrodynamics.scaling import (
    check_regime_validity,
    compute_effective_a_rms,
    compute_hankel_diffraction,
    compute_lg_encircled_energy_cdf,
    compute_lg_encircled_energy_xi,
    compute_lg_radial_envelope,
    compute_longitudinal_coherence_factor,
    compute_longitudinal_form_factor,
    compute_paraxial_scaling,
    fit_cone_scaling_power_law,
    fit_nonlinear_a0_correction,
    format_detector_placement_report,
    format_regime_warnings,
    measure_radiation_cone,
    recommend_detector_placement,
)


def test_lg_encircled_energy_cdf_and_quantiles() -> None:
    omega_0 = DEFAULT_LASER_FREQUENCY
    lambda_0 = (2.0 * math.pi * c) / omega_0
    w_0 = 5.0 * lambda_0
    laser_00 = LaguerreGaussBeamParameters(
        omega_0, lambda_0, 1.0, Polarizations.LINEAR_X.value, w_0, 0, 0
    )
    parax_00 = compute_paraxial_scaling(laser_00, gamma=2.0)

    # Exact (0, 0) 1 - e^{-2} = 0.86466471676... half-angle equals theta_0
    eta_1e2 = 1.0 - math.exp(-2.0)
    assert compute_lg_encircled_energy_xi(eta_1e2, p=0, l=0) == pytest.approx(
        2.0, rel=1e-12
    )
    assert parax_00.half_angle_for_containment(eta_1e2) == pytest.approx(
        parax_00.theta_0, rel=1e-12
    )

    # Cross-check analytical CDF and inverse quantiles against 2D Gauss-Legendre disk integration
    modes = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 2)]
    fractions = (0.5, 0.865, 0.9, 0.95, 0.99)
    for p, l in modes:
        for eta in fractions:
            xi_eta = compute_lg_encircled_energy_xi(eta, p=p, l=l)
            cdf_roundtrip = compute_lg_encircled_energy_cdf(xi_eta, p=p, l=l)
            assert cdf_roundtrip == pytest.approx(eta, abs=1e-10)

            r_eta = w_0 * math.sqrt(0.5 * xi_eta)
            disk = DiskDetectorParameters(
                radius=r_eta,
                num_radial=48,
                num_azimuthal=16,
                radial_sampling="gauss-legendre",
            )
            grid = build_detector_grid(disk, distance=100.0 * w_0, direction=-1)
            r_grid = np.hypot(
                grid.local_coords_2d[:, :, 0], grid.local_coords_2d[:, :, 1]
            )
            u = compute_lg_radial_envelope(r_grid, w_0, p=p, l=l, is_lg=True)
            power_captured = float(
                np.sum(grid.area_weights_2d * np.square(u))
            ) / (math.pi * w_0**2)
            assert power_captured == pytest.approx(eta, abs=1e-7)


def test_paraxial_scaling_kinematics_and_longitudinal_form_factor() -> None:
    omega_0 = DEFAULT_LASER_FREQUENCY
    lambda_0 = (2.0 * math.pi * c) / omega_0
    a_0 = 0.4
    E_0 = a_0 * m_e * c * omega_0 / abs(q)
    w_0 = 8.0 * lambda_0

    gauss = GaussianBeamParameters(
        omega_0, lambda_0, E_0, Polarizations.RIGHT_CIRCULAR.value, w_0
    )
    lg_01 = LaguerreGaussBeamParameters(
        omega_0, lambda_0, E_0, Polarizations.RIGHT_CIRCULAR.value, w_0, 0, 1
    )

    assert compute_effective_a_rms(a_0, p=0, l=0, is_lg=False) == pytest.approx(
        a_0 / math.sqrt(2.0), rel=1e-12
    )
    assert compute_effective_a_rms(a_0, p=0, l=0, is_lg=True) == pytest.approx(
        a_0, rel=1e-12
    )
    assert compute_effective_a_rms(a_0, p=0, l=1, is_lg=True) == pytest.approx(
        a_0 * math.exp(-0.5), rel=1e-12
    )
    assert compute_effective_a_rms(
        a_0, p=0, l=0, is_lg=True, mode="intensity-weighted"
    ) == pytest.approx(a_0 / math.sqrt(2.0), rel=1e-8)

    gamma = 3.0
    theta_in = math.radians(20.0)
    sc_g = compute_paraxial_scaling(gauss, gamma, incidence_angle=theta_in)
    sc_lg = compute_paraxial_scaling(lg_01, gamma, incidence_angle=0.0)

    _, theta_re, d0, _ = compute_relativistic_reflection_parameters(gamma, theta_in)
    assert sc_g.doppler_factor_linear == pytest.approx(d0, rel=1e-12)
    assert sc_g.reflection_angle == pytest.approx(theta_re, rel=1e-12)
    assert sc_g.waist_0_x == pytest.approx(
        w_0 * math.cos(theta_re) / math.cos(theta_in), rel=1e-12
    )
    assert sc_lg.theta_d4sigma == pytest.approx(
        sc_lg.theta_0 * math.sqrt(2.0), rel=1e-12
    )
    assert sc_lg.is_coherent_narrowed
    assert sc_lg.beam_radius_at(sc_lg.rayleigh_range_1) == pytest.approx(
        math.sqrt(2.0) * w_0, rel=1e-12
    )
    assert sc_lg.curvature_radius_at(sc_lg.rayleigh_range_1) == pytest.approx(
        2.0 * sc_lg.rayleigh_range_1, rel=1e-12
    )

    # Longitudinal form factor: first null occurs when (k_0 + k_1) * L_z = 2 * pi
    # -> L_z = lambda_0 / (1 + D)
    for g_val in (1.0, 2.5):
        _, _, d_lin, _ = compute_relativistic_reflection_parameters(g_val, 0.0)
        l_z_null = lambda_0 / (1.0 + d_lin)
        fz_zero = compute_longitudinal_form_factor(0.0, lambda_0, g_val, 0.0)
        fz_null = compute_longitudinal_form_factor(0.0, lambda_0, g_val, l_z_null)
        assert float(fz_zero) == pytest.approx(1.0, abs=1e-12)
        assert float(fz_null) == pytest.approx(0.0, abs=1e-12)

    coh = compute_longitudinal_coherence_factor(
        0.0, lambda_0, 2.5, lambda_0 / (1.0 + d0), num_electrons=100
    )
    assert float(coh) >= 0.01


def test_hankel_diffraction_unclipped_clipped_and_nonlinear() -> None:
    omega_0 = DEFAULT_LASER_FREQUENCY
    lambda_0 = (2.0 * math.pi * c) / omega_0
    w_0 = 15.0 * lambda_0
    gamma = 5.0
    a_0 = 1e-4
    E_0 = a_0 * m_e * c * omega_0 / abs(q)

    # 1. Unclipped limit (R_b = 5 w_0, linear): matches exact far-field LG_{p,l} to < 1e-4
    for p, l in [(0, 0), (0, 1), (1, 1), (0, 2)]:
        laser = LaguerreGaussBeamParameters(
            omega_0, lambda_0, E_0, Polarizations.LINEAR_X.value, w_0, p, l
        )
        parax = compute_paraxial_scaling(laser, gamma)
        hankel = compute_hankel_diffraction(
            laser,
            gamma,
            bunch_radius=5.0 * w_0,
            include_nonlinear_phase=False,
            include_relativistic_envelope=True,
        )

        # Analytical far-field LG amplitude normalized to peak
        xi = 2.0 * np.square(hankel.angles_rad / parax.theta_0)
        abs_l = abs(l)
        vortex = np.power(xi, 0.5 * abs_l) if abs_l > 0 else np.ones_like(xi)
        u_exact = vortex * np.exp(-0.5 * xi) * eval_genlaguerre(p, abs_l, xi)
        u_exact_norm = np.abs(u_exact) / float(np.max(np.abs(u_exact)))
        u_hankel_norm = np.abs(hankel.field_amplitude) / float(
            np.max(np.abs(hankel.field_amplitude))
        )
        assert float(np.max(np.abs(u_hankel_norm - u_exact_norm))) < 1e-4
        assert hankel.encircled_half_angles[0.9] == pytest.approx(
            parax.encircled_half_angles[0.9], rel=2e-3
        )

    # 2. Clipped aperture (R_b = 0.6 w_0): Airy broadening & secondary rings
    laser_00 = LaguerreGaussBeamParameters(
        omega_0, lambda_0, E_0, Polarizations.LINEAR_X.value, w_0, 0, 0
    )
    parax_00 = compute_paraxial_scaling(laser_00, gamma)
    hankel_clip = compute_hankel_diffraction(
        laser_00,
        gamma,
        bunch_radius=0.6 * w_0,
        include_nonlinear_phase=False,
    )
    assert hankel_clip.encircled_half_angles[0.9] > 1.3 * parax_00.encircled_half_angles[0.9]
    assert len(hankel_clip.airy_peak_angles) >= 2
    assert len(hankel_clip.airy_null_angles) >= 1

    # 3. High a_0 nonlinear wavefront curvature & temporal averaging consistency
    E_nl = 0.8 * m_e * c * omega_0 / abs(q)
    laser_nl = LaguerreGaussBeamParameters(
        omega_0, lambda_0, E_nl, Polarizations.LINEAR_X.value, 5.0 * lambda_0, 0, 0
    )
    period_0 = (2.0 * math.pi) / omega_0
    pulse = CosineSquaredPulseParameters(phi_0=6.0 * period_0, tau_0=6.0 * period_0)
    hankel_lin = compute_hankel_diffraction(
        laser_nl, 2.0, 15.0 * lambda_0, pulse_parameters=pulse, include_nonlinear_phase=False
    )
    hankel_nl = compute_hankel_diffraction(
        laser_nl, 2.0, 15.0 * lambda_0, pulse_parameters=pulse, include_nonlinear_phase=True
    )
    assert hankel_nl.peak_nonlinear_phase_rad > 1.0
    assert hankel_nl.encircled_half_angles[0.9] > hankel_lin.encircled_half_angles[0.9]

    E_tiny = 1e-4 * m_e * c * omega_0 / abs(q)
    laser_tiny = LaguerreGaussBeamParameters(
        omega_0, lambda_0, E_tiny, Polarizations.LINEAR_X.value, 5.0 * lambda_0, 0, 0
    )
    h_static = compute_hankel_diffraction(
        laser_tiny, 2.0, 15.0 * lambda_0, pulse_parameters=pulse, temporal_average=False
    )
    h_tavg = compute_hankel_diffraction(
        laser_tiny, 2.0, 15.0 * lambda_0, pulse_parameters=pulse, temporal_average=True
    )
    np.testing.assert_allclose(
        h_tavg.normalized_intensity, h_static.normalized_intensity, atol=1e-4
    )


def test_measure_radiation_cone_disk_and_rect() -> None:
    omega_1 = 0.5
    lambda_1 = (2.0 * math.pi * c) / omega_1
    w_0 = 25.0 * lambda_1
    z_r = (math.pi * w_0**2) / lambda_1
    r_det = 20.0 * z_r
    w_1 = w_0 * math.sqrt(1.0 + (r_det / z_r) ** 2)

    p, l = 1, 2
    disk_params = DiskDetectorParameters(
        radius=4.5 * w_1,
        num_radial=48,
        num_azimuthal=48,
        radial_sampling="gauss-legendre",
    )
    disk_grid = build_detector_grid(disk_params, distance=r_det, direction=-1)
    x_d = disk_grid.local_coords_2d[:, :, 0]
    y_d = disk_grid.local_coords_2d[:, :, 1]
    r_d = np.hypot(x_d, y_d)
    phi_d = np.arctan2(y_d, x_d)
    u_d = compute_lg_radial_envelope(r_d, w_1, p=p, l=l, is_lg=True)
    E_d = np.zeros((*disk_grid.grid_shape, 3), dtype=np.complex128)
    E_d[:, :, 0] = u_d * np.exp(1j * l * phi_d)

    cone_disk = measure_radiation_cone(
        disk_grid, E_d, omega_1, radial_index=p, azimuthal_index=l
    )
    expected_d4sigma = (w_1 / r_det) * math.sqrt(2 * p + abs(l) + 1)
    assert cone_disk.theta_d4sigma == pytest.approx(expected_d4sigma, rel=5e-4)
    assert cone_disk.effective_waist == pytest.approx(w_1, rel=5e-4)
    assert cone_disk.ellipticity == pytest.approx(1.0, abs=1e-6)
    for eta in (0.5, 0.865, 0.9, 0.95, 0.99):
        expected_r = w_1 * math.sqrt(0.5 * compute_lg_encircled_energy_xi(eta, p=p, l=l))
        expected_th = math.atan(expected_r / r_det)
        assert cone_disk.encircled_half_angles[eta] == pytest.approx(
            expected_th, rel=1e-3
        )

    # Shifted / elliptical rectangular detector check
    rect_params = DetectorParameters(
        width=9.0 * w_1, height=9.0 * w_1, grid_size_x=96, grid_size_y=96
    )
    rect_grid = build_detector_grid(rect_params, distance=r_det, direction=-1)
    x_r = rect_grid.local_coords_2d[:, :, 0] - 0.35 * w_1
    y_r = rect_grid.local_coords_2d[:, :, 1] + 0.2 * w_1
    E_r = np.zeros((*rect_grid.grid_shape, 3), dtype=np.complex128)
    E_r[:, :, 0] = np.exp(-(np.square(x_r / w_1) + np.square(y_r / (0.5 * w_1))))

    cone_rect = measure_radiation_cone(rect_grid, E_r, omega_1)
    assert cone_rect.centroid_x == pytest.approx(0.35 * w_1, rel=1e-3)
    assert cone_rect.centroid_y == pytest.approx(-0.2 * w_1, rel=1e-3)
    assert cone_rect.ellipticity == pytest.approx(2.0, rel=2e-3)
    assert cone_rect.theta_d4sigma == pytest.approx(
        math.sqrt(2.0 * ((0.5 * w_1) ** 2 + (0.25 * w_1) ** 2)) / r_det, rel=2e-3
    )


def test_recommend_detector_placement_and_flying_mirror_containment(jax_config) -> None:
    omega_0 = DEFAULT_LASER_FREQUENCY
    lambda_0 = (2.0 * math.pi * c) / omega_0
    period_0 = (2.0 * math.pi) / omega_0
    a_0 = 0.01
    E_0 = a_0 * m_e * c * omega_0 / abs(q)
    w_0 = 5.0 * lambda_0

    laser = LaguerreGaussBeamParameters(
        omega_0,
        lambda_0,
        E_0,
        Polarizations.LINEAR_X.value,
        w_0,
        radial_index=0,
        azimuthal_index=1,
    )
    beta = 0.5
    gamma = 1.0 / math.sqrt(1.0 - beta**2)
    tau_0 = 6.0 * period_0
    t_coll = (tau_0 + 1.5 * period_0) / (1.0 + beta)
    pulse = CosineSquaredPulseParameters(phi_0=t_coll, tau_0=tau_0)

    # Wide sheet should NOT inflate distance beyond N_R * r_99_inc^2 / lambda_1
    rec_wide = recommend_detector_placement(
        laser, gamma, bunch_radius=10.0 * w_0, pulse_parameters=pulse, min_rayleighs=12.0
    )
    rec_normal = recommend_detector_placement(
        laser, gamma, bunch_radius=2.0 * w_0, pulse_parameters=pulse, min_rayleighs=12.0
    )
    assert rec_wide.distance_au == pytest.approx(rec_normal.distance_au, rel=1e-12)
    assert rec_normal.distance_rayleighs >= 12.0
    assert isinstance(rec_normal.detector_parameters, DiskDetectorParameters)
    assert rec_normal.detector_parameters.num_azimuthal >= 64
    assert rec_normal.detector_parameters.num_radial >= 32

    report = format_detector_placement_report(rec_normal)
    assert "Detector Placement" in report
    assert "mrad" in report
    assert "FAR-FIELD" in report

    # Fixed distance override flagging Fresnel regime
    rec_near = recommend_detector_placement(
        laser,
        gamma,
        bunch_radius=2.0 * w_0,
        pulse_parameters=pulse,
        fixed_distance_m=0.1 * rec_normal.min_far_field_distance_au * BOHR_RADIUS_M,
        detector_shape="rect",
    )
    assert not rec_near.is_far_field
    assert isinstance(rec_near.detector_parameters, DetectorParameters)

    # End-to-end flying-mirror simulation using recommended placement geometry
    sim_disk = DiskDetectorParameters(
        radius=rec_normal.aperture_radius_au,
        num_radial=16,
        num_azimuthal=24,
        radial_sampling="gauss-legendre",
    )
    grid = build_detector_grid(sim_disk, distance=rec_normal.distance_au, direction=-1)
    det_pos_jnp = jnp.asarray(grid.lab_positions_flat)

    sheet_radius = 2.0 * w_0
    num_electrons = 512
    init_pos = jnp.asarray(
        to_position_four_vectors(
            generate_initial_positions_on_thin_sheet(
                disk_radius=sheet_radius,
                num_particles=num_electrons,
                z_center=beta * c * t_coll,
                sampling_method="polar-grid",
            )
        )
    )
    init_mom = jnp.asarray(
        generate_initial_particle_momenta_moving_towards_laser(
            num_electrons, gamma, m_e
        )
    )

    omega_1 = rec_normal.paraxial.omega_1
    quad = build_frequency_quadrature(
        omega_center=omega_1, bandwidth_fraction=0.8, num_frequencies=12
    )
    freqs_jnp = jnp.asarray(quad.frequencies)
    ref_freq_jnp = jnp.array([omega_1], dtype=jnp.float64)
    dt = period_0 / 40.0
    num_steps = round((2.0 * t_coll) / dt)

    @jdc.jit
    def run_sim():
        def step_fn(carry, _):
            pos, mom, E_mf, B_mf, E_ref, B_ref = carry
            new_pos, new_mom = integration_step_rk4_lab_time(
                pos, mom, dt, laser, pulse
            )
            dE_mf, dB_mf = compute_coherent_detector_fields_multifreq(
                new_pos,
                new_mom,
                init_pos,
                det_pos_jnp,
                freqs_jnp,
                is_lab_time=True,
                initial_momentum=init_mom,
                pixel_batch_size=64,
            )
            dE_ref, dB_ref = compute_coherent_detector_fields_multifreq(
                new_pos,
                new_mom,
                init_pos,
                det_pos_jnp,
                ref_freq_jnp,
                is_lab_time=True,
                initial_momentum=init_mom,
                pixel_batch_size=64,
            )
            return (
                new_pos,
                new_mom,
                E_mf + dt * dE_mf,
                B_mf + dt * dB_mf,
                E_ref + dt * dE_ref[:, 0, :],
                B_ref + dt * dB_ref[:, 0, :],
            ), None

        n_det = len(det_pos_jnp)
        init_carry = (
            init_pos,
            init_mom,
            jnp.zeros((n_det, len(freqs_jnp), 3), dtype=jnp.complex128),
            jnp.zeros((n_det, len(freqs_jnp), 3), dtype=jnp.complex128),
            jnp.zeros((n_det, 3), dtype=jnp.complex128),
            jnp.zeros((n_det, 3), dtype=jnp.complex128),
        )
        final_carry, _ = jax.lax.scan(step_fn, init_carry, None, length=num_steps)
        return final_carry[2], final_carry[3], final_carry[4], final_carry[5]

    E_mf, B_mf, E_ref, B_ref = run_sim()
    cone = measure_radiation_cone(
        grid,
        np.asarray(E_ref),
        omega_1,
        magnetic_field=np.asarray(B_ref),
        radial_index=0,
        azimuthal_index=1,
    )
    assert cone.theta_d4sigma == pytest.approx(
        rec_normal.paraxial.theta_d4sigma, rel=0.05
    )
    assert cone.encircled_half_angles[0.5] == pytest.approx(
        rec_normal.paraxial.encircled_half_angles[0.5], rel=0.05
    )
    assert cone.encircled_half_angles[0.9] == pytest.approx(
        rec_normal.paraxial.encircled_half_angles[0.9], rel=0.05
    )

    u_inc = compute_incident_beam_energy(laser, pulse)
    refl = compute_thin_sheet_reflectivity(
        num_electrons,
        sheet_radius,
        gamma,
        omega_0,
        incident_energy_au=u_inc,
        doppler_factor=rec_normal.paraxial.doppler_factor,
    )
    u_theory = refl.weak_theory_energy_au
    det_total = compute_detector_total_energy(
        grid.reshape_to_grid(np.asarray(E_mf)),
        grid.reshape_to_grid(np.asarray(B_mf)),
        grid.area_weights_2d,
        quad.weights,
        normal_vector=grid.normal_local,
    )
    assert det_total.total_energy_au >= 0.95 * u_theory


def test_power_law_fit_and_scaling_plots_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    records = []
    for g in (1.5, 2.0, 3.0, 5.0):
        for w in (3.0, 6.0, 12.0):
            for m_ord in (1.0, 2.0, 4.0):
                val = 2.5 * (g**-2.0) * (w**-1.0) * (m_ord**0.5)
                records.append(
                    {
                        "gamma": g,
                        "w0_lambda": w,
                        "mode_factor": math.sqrt(m_ord),
                        "theta_90_sim": val,
                    }
                )
    fit = fit_cone_scaling_power_law(
        records,
        target_key="theta_90_sim",
        feature_keys=("gamma", "w0_lambda", "mode_factor"),
    )
    assert fit.exponents["gamma"] == pytest.approx(-2.0, abs=1e-10)
    assert fit.exponents["w0_lambda"] == pytest.approx(-1.0, abs=1e-10)
    assert fit.exponents["mode_factor"] == pytest.approx(1.0, abs=1e-10)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-12)

    a0_vals = np.array([0.05, 0.2, 0.5, 0.8])
    th_vals = 4.0 * (1.0 + 0.75 * np.square(a0_vals))
    th0, c_a, r2 = fit_nonlinear_a0_correction(a0_vals, th_vals)
    assert th0 == pytest.approx(4.0, rel=1e-10)
    assert c_a == pytest.approx(0.75, rel=1e-10)
    assert r2 == pytest.approx(1.0, abs=1e-12)

    # Plotting smoke checks
    style = build_plot_style(formats="png")
    x = np.array([1.5, 2.0, 3.0, 4.0])
    fig1 = plt.figure()
    plot_radiation_scaling_sweep(
        fig1,
        x,
        {"theta_90": 10.0 / (x**2)},
        paraxial_series={"theta_90": 10.0 / (x**2)},
        hankel_series={"theta_90": 10.2 / (x**2)},
        fit_annotation="Test fit",
        style=style,
    )
    fig1.savefig(tmp_path / "sweep.png")
    plt.close(fig1)
    assert (tmp_path / "sweep.png").is_file()

    ang = np.linspace(0.0, 10.0, 64)
    inten = np.exp(-0.2 * np.square(ang))
    cdf = 1.0 - np.exp(-0.2 * np.square(ang))
    fig2 = plt.figure()
    plot_cone_radial_cross_section(
        fig2,
        ang,
        inten,
        cdf,
        paraxial_angles_mrad=ang,
        paraxial_intensity=inten,
        paraxial_cdf=cdf,
        hankel_angles_mrad=ang,
        hankel_intensity=inten,
        hankel_cdf=cdf,
        style=style,
    )
    fig2.savefig(tmp_path / "cross_section.png")
    plt.close(fig2)
    assert (tmp_path / "cross_section.png").is_file()

    g_grid = np.array([1.5, 2.0, 4.0])
    w_grid = np.array([3.0, 5.0, 10.0])
    d_grid = rng.uniform(0.05, 1.5, size=(3, 3))
    a_grid = rng.uniform(0.2, 5.0, size=(3, 3))
    fig3 = plt.figure()
    plot_detector_placement_nomogram(fig3, g_grid, w_grid, d_grid, a_grid, style=style)
    fig3.savefig(tmp_path / "nomogram.png")
    plt.close(fig3)
    assert (tmp_path / "nomogram.png").is_file()

    # CLI placement & --plot-only smoke run isolated to tmp_path
    cli_script = (
        Path(__file__).resolve().parent.parent / "scripts" / "radiation_scaling_study.py"
    )
    run_tag = "pytest_placement_smoke"
    res1 = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--sweep",
            "placement",
            "--run-tag",
            run_tag,
            "--plot-output-dir",
            str(tmp_path / "plots1"),
            "--plot-formats",
            "png",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Detector Placement" in res1.stdout
    assert (tmp_path / "runs" / "radiation_scaling" / run_tag / "placement_summary.json").is_file()
    assert (tmp_path / "plots1" / "placement_nomogram.png").is_file()

    subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--plot-only",
            "--run-dir",
            str(tmp_path / "runs" / "radiation_scaling" / run_tag),
            "--plot-output-dir",
            str(tmp_path / "plots2"),
            "--plot-formats",
            "png",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (tmp_path / "plots2" / "placement_nomogram.png").is_file()


def test_regime_validity_checks_and_cli_warnings(tmp_path: Path) -> None:
    omega_0 = DEFAULT_LASER_FREQUENCY
    lambda_0 = (2.0 * math.pi * c) / omega_0
    period_0 = (2.0 * math.pi) / omega_0
    pulse = CosineSquaredPulseParameters(phi_0=6.0 * period_0, tau_0=6.0 * period_0)

    # 1. Clean baseline flying-mirror setup triggers no warnings
    e0_clean = 0.05 * m_e * c * omega_0 / abs(q)
    laser_clean = LaguerreGaussBeamParameters(
        omega_0, lambda_0, e0_clean, Polarizations.LINEAR_X.value, 5.0 * lambda_0, 0, 1
    )
    parax_clean = compute_paraxial_scaling(laser_clean, gamma=2.0)
    assert parax_clean.is_paraxial_valid
    clean_rep = check_regime_validity(
        parax_clean,
        pulse_parameters=pulse,
        bunch_radius=12.5 * lambda_0,
        num_electrons=512,
        steps_per_period=100,
        detector_distance=15.0 * parax_clean.rayleigh_range_1,
    )
    assert not clean_rep.has_warnings
    assert "all physical and numerical checks passed" in format_regime_warnings(clean_rep)

    # 2. Mirror reversal at a_0 = 10, gamma = 2
    e0_rev = 10.0 * m_e * c * omega_0 / abs(q)
    laser_rev = LaguerreGaussBeamParameters(
        omega_0, lambda_0, e0_rev, Polarizations.LINEAR_X.value, 5.0 * lambda_0, 0, 1
    )
    parax_rev = compute_paraxial_scaling(laser_rev, gamma=2.0)
    assert not parax_rev.is_paraxial_valid
    rev_rep = check_regime_validity(parax_rev, pulse_parameters=pulse)
    assert rev_rep.has_critical
    assert "mirror_reversal" in rev_rep.codes

    # 3. High-gamma / high-a0 QED, radiation reaction, harmonics, and RK4 timestep limits
    e0_qed = 25.0 * m_e * c * omega_0 / abs(q)
    laser_qed = LaguerreGaussBeamParameters(
        omega_0, lambda_0, e0_qed, Polarizations.LINEAR_X.value, 10.0 * lambda_0, 0, 0
    )
    qed_rep = check_regime_validity(
        laser_qed,
        gamma=500.0,
        pulse_parameters=pulse,
        steps_per_period=100,
    )
    assert qed_rep.chi_e > 0.05
    assert qed_rep.radiation_reaction_loss_fraction > 0.01
    assert "quantum_qed" in qed_rep.codes
    assert "radiation_reaction" in qed_rep.codes
    assert "nonlinear_harmonics" in qed_rep.codes
    assert "rk4_timestep" in qed_rep.codes

    # 4. Tight focus, longitudinal dephasing, near-field detector, collective screening
    laser_tight = LaguerreGaussBeamParameters(
        omega_0, lambda_0, e0_clean, Polarizations.LINEAR_X.value, 2.0 * lambda_0, 0, 1
    )
    parax_tight = compute_paraxial_scaling(laser_tight, gamma=2.0)
    edge_rep = check_regime_validity(
        parax_tight,
        pulse_parameters=pulse,
        bunch_radius=2.0 * lambda_0,
        bunch_thickness=2.0 * parax_tight.wavelength_1,
        num_electrons=10**12,
        detector_distance=0.5 * parax_tight.rayleigh_range_1,
    )
    assert "nonparaxial_focus" in edge_rep.codes
    assert "longitudinal_dephasing" in edge_rep.codes
    assert "near_field_detector" in edge_rep.codes
    assert "collective_screening" in edge_rep.codes

    # 5. CLI placement mode emits warning and records regime_validity JSON
    cli_script = (
        Path(__file__).resolve().parent.parent / "scripts" / "radiation_scaling_study.py"
    )
    run_tag = "pytest_warn_smoke"
    res = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--sweep",
            "placement",
            "--gamma",
            "2.0",
            "--a0",
            "10.0",
            "--run-tag",
            run_tag,
            "--plot-output-dir",
            str(tmp_path / "plots_warn"),
            "--plot-formats",
            "png",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "mirror_reversal" in res.stdout
    summary = json.loads(
        (
            tmp_path / "runs" / "radiation_scaling" / run_tag / "placement_summary.json"
        ).read_text()
    )
    assert summary["regime_validity"]["has_critical"] is True
    assert "mirror_reversal" in [
        w["code"] for w in summary["regime_validity"]["warnings"]
    ]
