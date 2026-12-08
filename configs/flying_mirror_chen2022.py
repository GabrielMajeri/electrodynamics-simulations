"""Chen et al., Scientific Reports 12:12524 (2022): oblique OAM flying mirror reflection."""

from math import cos, radians, sin, sqrt

from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.detectors.placement import AutoPlacement
from electrodynamics.dynamics.integrators import LabTimeRK4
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
    RadialSpectrum,
)
from electrodynamics.optics.beams import LaguerreGaussBeam
from electrodynamics.optics.fields import LaserPulse
from electrodynamics.optics.polarization import Polarizations
from electrodynamics.optics.pulses import GaussianPulse
from electrodynamics.targets.bunch import Target
from electrodynamics.targets.geometries import ThinSheetGeometry
from electrodynamics.targets.momenta import MonoenergeticBeam


def build_config() -> SimulationConfig:
    u = LaserUnits.ti_sapphire()
    a_0 = 0.1
    beta = 0.5
    gamma = 1.0 / sqrt(1.0 - beta**2)
    theta_in = radians(30.0)
    waist_radius = 6.25 * u.lambda_0
    sheet_radius = 16.0 * u.lambda_0

    tau_ref = 10.0 * u.T_0
    t_coll = (tau_ref + (sheet_radius * abs(sin(theta_in))) / c + 1.5 * u.T_0) / (
        1.0 + beta * cos(theta_in)
    )
    z_mirror_initial = beta * c * t_coll

    pulse = LaserPulse(
        beam=LaguerreGaussBeam.from_a0(
            frequency=u.omega_0,
            a_0=a_0,
            polarization=Polarizations.LINEAR_X.value,
            waist_radius=waist_radius,
            radial_index=0,
            azimuthal_index=1,
            exact_paraxial=True,
        ),
        envelope=GaussianPulse(phi_0=t_coll, tau_0=8.0 * u.T_0),
        incidence_angle=theta_in,
    )

    placement = AutoPlacement(
        shape="rect",
        grid_size=64,
        min_rayleighs=12.0,
        min_distance=5000.0 * u.lambda_0,
        span_in_reflected_waists=5.0,
        direction=-1,
    )

    return SimulationConfig(
        name="flying_mirror_chen2022",
        fields=pulse,
        target=Target(
            geometry=ThinSheetGeometry(
                radius=sheet_radius,
                num_particles=2048,
                z_center=z_mirror_initial,
                thickness=0.0,
                sampling="polar-grid",
            ),
            momentum=MonoenergeticBeam(gamma=gamma),
        ),
        stepper=LabTimeRK4(),
        time=TimeGrid(start_time=0.0, end_time=2.0 * t_coll, time_step=u.T_0 / 150),
        observables=(
            Detector2D(placement=placement, record_incoherent=True),
            DetectorMultifreq(bandwidth_fraction=0.6, num_frequencies=16),
            PointSpectrum(window_fraction=0.4, num_frequencies=256),
            LarmorEnergy(),
            RadialSpectrum(num_angles=64, num_frequencies=256),
        ),
        run=RunConfig(batch_size=1024, seed=42),
    )
