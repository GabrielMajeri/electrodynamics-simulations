import math

import jax.numpy as jnp
import numpy as np
import pytest

from electrodynamics.constants import DEFAULT_LASER_FREQUENCY
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.optics import (
    BeamProfile,
    ConstantEnvelope,
    CosineSquaredPulse,
    FieldSuperposition,
    FlatTopGaussianPulse,
    GaussianBeam,
    GaussianPulse,
    LaguerreGaussBeam,
    LaserPulse,
    PlaneWave,
    Polarizations,
    PulseEnvelope,
)


def _sample_beams() -> list[BeamProfile]:
    freq = DEFAULT_LASER_FREQUENCY
    wl = (2.0 * math.pi * c) / freq
    return [
        PlaneWave.from_a0(freq, 0.2, Polarizations.LINEAR_X.value),
        GaussianBeam.from_a0(
            freq, 0.2, Polarizations.LINEAR_Y.value, waist_radius=6.0 * wl
        ),
        LaguerreGaussBeam.from_a0(
            freq,
            0.2,
            Polarizations.RIGHT_CIRCULAR.value,
            waist_radius=6.0 * wl,
            radial_index=1,
            azimuthal_index=-2,
        ),
    ]


def _sample_pulses() -> list[PulseEnvelope]:
    return [
        ConstantEnvelope(duration=20.0),
        GaussianPulse(phi_0=10.0, tau_0=50.0),
        CosineSquaredPulse(phi_0=10.0, tau_0=60.0),
        FlatTopGaussianPulse(phi_0=10.0, tau_0=40.0, peak_duration_periods=3),
    ]


@pytest.mark.parametrize("beam", _sample_beams())
def test_beam_profile_contract(jax_config, beam: BeamProfile) -> None:
    assert beam.a_0 == pytest.approx(0.2, rel=1e-12)
    pos = jnp.array([[0.0, 20.0, -15.0, 10.0], [10.0, -5.0, 8.0, -4.0]])
    em = beam.evaluate_fields(pos)
    assert em.electric_field.shape == (2, 3)
    assert em.magnetic_field.shape == (2, 3)

    # Lorentz-force magnetic field scaling: |B_perp| == |E_perp| / c
    e_perp = np.hypot(em.electric_field[:, 0], em.electric_field[:, 1])
    b_perp = np.hypot(em.magnetic_field[:, 0], em.magnetic_field[:, 1])
    np.testing.assert_allclose(b_perp, e_perp / c, rtol=1e-12)

    x = np.linspace(-50.0, 50.0, 16)
    y = np.linspace(-50.0, 50.0, 16)
    xg, yg = np.meshgrid(x, y, indexing="ij")
    intensity = beam.transverse_intensity_normalized(xg, yg, z=0.0)
    assert intensity.shape == (16, 16)
    assert np.all(intensity >= 0.0)

    if beam.transverse_power_integral() is not None:
        frac = beam.interception_fraction(aperture_radius=1e7, z_plane=0.0)
        assert frac == pytest.approx(1.0, abs=1e-6)
        assert (
            0.0
            < beam.interception_fraction(
                aperture_radius=beam.wavelength * 3.0, incidence_angle=0.3
            )
            < 1.0
        )


@pytest.mark.parametrize("envelope", _sample_pulses())
def test_pulse_envelope_contract(jax_config, envelope: PulseEnvelope) -> None:
    lo, hi = envelope.sample_window()
    assert lo < hi
    phi = np.linspace(lo, hi, 4096)
    vals_jax = np.asarray(envelope.evaluate(jnp.asarray(phi)))
    vals_np = envelope.evaluate_numpy(phi)
    np.testing.assert_allclose(vals_jax, vals_np, rtol=1e-12, atol=1e-12)

    num_integral = float(np.trapezoid(vals_np**2, phi))
    assert num_integral == pytest.approx(envelope.energy_integral(), rel=1e-3)


def test_laser_pulse_normalization_and_superposition(jax_config) -> None:
    freq = DEFAULT_LASER_FREQUENCY
    wl = (2.0 * math.pi * c) / freq
    waist = 10.0 * wl
    env = GaussianPulse(phi_0=0.0, tau_0=5.0 * (2.0 * math.pi / freq))

    gauss_beam = GaussianBeam.from_a0(
        freq, 0.1, Polarizations.LINEAR_X.value, waist_radius=waist
    )
    lg_00 = LaguerreGaussBeam.from_a0(
        freq,
        0.1,
        Polarizations.LINEAR_X.value,
        waist_radius=waist,
        radial_index=0,
        azimuthal_index=0,
    )
    p_gauss = LaserPulse(beam=gauss_beam, envelope=env)
    p_lg = LaserPulse(beam=lg_00, envelope=env)
    assert p_lg.incident_energy() == pytest.approx(
        2.0 * p_gauss.incident_energy(), rel=1e-12
    )

    # FieldSuperposition equals sum of individual pulses
    probe = LaserPulse(
        beam=PlaneWave.from_a0(freq, 0.05, Polarizations.LINEAR_Y.value),
        envelope=CosineSquaredPulse(phi_0=0.0, tau_0=100.0),
        direction=-1,
        focal_position=50.0,
    )
    sup = FieldSuperposition((p_lg, probe))
    pos = jnp.array([[10.0, 20.0, -10.0, 25.0]])
    em_sup = sup.evaluate(pos)
    em_1 = p_lg.evaluate(pos)
    em_2 = probe.evaluate(pos)
    np.testing.assert_allclose(
        em_sup.electric_field, em_1.electric_field + em_2.electric_field, rtol=1e-13
    )
    np.testing.assert_allclose(
        em_sup.magnetic_field, em_1.magnetic_field + em_2.magnetic_field, rtol=1e-13
    )


def test_lg_hu2018_on_axis_ez(jax_config) -> None:
    freq = DEFAULT_LASER_FREQUENCY
    wl = (2.0 * math.pi * c) / freq
    waist = 6.0 * wl
    period = (2.0 * math.pi) / freq
    tc = jnp.asarray(np.linspace(0.0, period, 64, endpoint=False) * c)
    pos = jnp.column_stack(
        [tc, jnp.zeros_like(tc), jnp.zeros_like(tc), jnp.zeros_like(tc)]
    )

    beam_aligned = LaguerreGaussBeam.from_a0(
        freq,
        0.1,
        Polarizations.RIGHT_CIRCULAR.value,
        waist_radius=waist,
        radial_index=0,
        azimuthal_index=1,
        exact_paraxial=True,
    )
    em_aligned = beam_aligned.evaluate_fields(pos)
    expected_ez_amp = (
        2.0
        * math.sqrt(2.0)
        * beam_aligned.amplitude
        / (beam_aligned.wavenumber * beam_aligned.waist_radius)
    )
    assert float(jnp.max(jnp.abs(em_aligned.electric_field[:, 2]))) == pytest.approx(
        expected_ez_amp, rel=1e-5
    )

    beam_cancelled = LaguerreGaussBeam.from_a0(
        freq,
        0.1,
        Polarizations.LEFT_CIRCULAR.value,
        waist_radius=waist,
        radial_index=0,
        azimuthal_index=1,
        exact_paraxial=True,
    )
    em_cancelled = beam_cancelled.evaluate_fields(pos)
    np.testing.assert_allclose(em_cancelled.electric_field[:, 2], 0.0, atol=1e-14)
