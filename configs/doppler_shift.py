"""Point Doppler-shifted radiation spectrum study on a relativistic electron disk."""

from math import sqrt

from electrodynamics.dynamics.integrators import ProperTimeRK4
from electrodynamics.dynamics.radiation import compute_doppler_shift_factor
from electrodynamics.engine.config import (
    LaserUnits,
    RunConfig,
    SimulationConfig,
    TimeGrid,
)
from electrodynamics.engine.observables import PointSpectrum
from electrodynamics.optics.beams import LaguerreGaussBeam
from electrodynamics.optics.fields import LaserPulse
from electrodynamics.optics.polarization import Polarizations
from electrodynamics.optics.pulses import FlatTopGaussianPulse
from electrodynamics.targets.bunch import Target
from electrodynamics.targets.geometries import DiskGeometry
from electrodynamics.targets.momenta import MonoenergeticBeam


def build_config() -> SimulationConfig:
    u = LaserUnits.ti_sapphire()
    a_0 = 0.1
    gamma = 2.0
    waist_radius = 75.0 * u.lambda_0
    tau_0 = 5.0 * u.T_0
    phi_0 = 5.0 * tau_0
    peak_duration_periods = 10

    stretching_factor = gamma + sqrt(max(0.0, gamma**2 - 1.0))
    end_time = (10.0 * tau_0 + peak_duration_periods * tau_0) / stretching_factor
    time_step = (u.T_0 / 100.0) / stretching_factor
    central_frequency = u.omega_0 * compute_doppler_shift_factor(gamma=gamma, a_0=a_0)

    pulse = LaserPulse(
        beam=LaguerreGaussBeam.from_a0(
            frequency=u.omega_0,
            a_0=a_0,
            polarization=Polarizations.RIGHT_CIRCULAR.value,
            waist_radius=waist_radius,
            radial_index=2,
            azimuthal_index=-2,
            exact_paraxial=True,
        ),
        envelope=FlatTopGaussianPulse(
            phi_0=phi_0,
            tau_0=tau_0,
            peak_duration_periods=peak_duration_periods,
        ),
    )

    return SimulationConfig(
        name="doppler_shift",
        fields=pulse,
        target=Target(
            geometry=DiskGeometry(radius=100.0 * u.lambda_0, num_particles=4096),
            momentum=MonoenergeticBeam(gamma=gamma),
        ),
        stepper=ProperTimeRK4(),
        time=TimeGrid(start_time=0.0, end_time=end_time, time_step=time_step),
        observables=(
            PointSpectrum(
                position=(
                    15.0 * u.lambda_0,
                    -15.0 * u.lambda_0,
                    -25_000.0 * u.lambda_0,
                ),
                central_frequency=central_frequency,
                window_fraction=0.2,
                num_frequencies=256,
            ),
        ),
        run=RunConfig(batch_size=1024, seed=42),
    )
