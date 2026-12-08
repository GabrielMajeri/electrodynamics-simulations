"""OAM transfer study: LG laser scattering off an extended transverse disk bunch."""

from math import sqrt

from electrodynamics.detectors.geometries import RectDetector
from electrodynamics.detectors.placement import FixedPlacement
from electrodynamics.dynamics.integrators import ProperTimeRK4
from electrodynamics.dynamics.radiation import compute_doppler_shift_factor
from electrodynamics.engine.config import (
    LaserUnits,
    RunConfig,
    SimulationConfig,
    TimeGrid,
)
from electrodynamics.engine.observables import (
    Detector2D,
    DetectorMultifreq,
    LarmorEnergy,
    PointSpectrum,
)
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
    gamma = 1.0
    waist_radius = 75.0 * u.lambda_0
    tau_0 = 5.0 * u.T_0
    phi_0 = 5.0 * tau_0
    peak_duration_periods = 10

    stretching_factor = gamma + sqrt(max(0.0, gamma**2 - 1.0))
    end_time = (10.0 * tau_0 + peak_duration_periods * tau_0) / stretching_factor
    time_step = (u.T_0 / 100.0) / stretching_factor

    central_frequency = u.omega_0 * compute_doppler_shift_factor(gamma=gamma, a_0=a_0)
    z_distance = 25_000.0 * u.lambda_0
    det_span = 10.0 * waist_radius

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

    placement = FixedPlacement(
        geometry=RectDetector(
            width=det_span, height=det_span, grid_size_x=64, grid_size_y=64
        ),
        distance=z_distance,
        reflection_angle=0.0,
        direction=-1,
    )

    return SimulationConfig(
        name="oam_transfer",
        fields=pulse,
        target=Target(
            geometry=DiskGeometry(radius=100.0 * u.lambda_0, num_particles=1024),
            momentum=MonoenergeticBeam(gamma=gamma),
        ),
        stepper=ProperTimeRK4(),
        time=TimeGrid(start_time=0.0, end_time=end_time, time_step=time_step),
        observables=(
            Detector2D(
                placement=placement,
                frequency=central_frequency,
                record_incoherent=True,
            ),
            DetectorMultifreq(
                placement=placement,
                central_frequency=central_frequency,
                bandwidth_fraction=0.6,
                num_frequencies=16,
            ),
            PointSpectrum(
                position=(0.0, 0.0, -z_distance),
                central_frequency=central_frequency,
                window_fraction=0.2,
                num_frequencies=256,
            ),
            LarmorEnergy(),
        ),
        run=RunConfig(batch_size=512, seed=42),
    )
