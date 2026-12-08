"""Hu et al., Scientific Reports 8:7282 (2018): nanofiber attosecond bunching & OAM."""

from electrodynamics.detectors.geometries import RectDetector
from electrodynamics.detectors.placement import FixedPlacement
from electrodynamics.dynamics.integrators import LabTimeRK4
from electrodynamics.engine.config import (
    LaserUnits,
    RunConfig,
    SimulationConfig,
    TimeGrid,
)
from electrodynamics.engine.observables import (
    BeamOAMHistory,
    Detector2D,
    PointSpectrum,
    Snapshots,
)
from electrodynamics.optics.beams import LaguerreGaussBeam
from electrodynamics.optics.fields import LaserPulse
from electrodynamics.optics.polarization import resolve_circular_polarization
from electrodynamics.optics.pulses import CosineSquaredPulse
from electrodynamics.targets.bunch import Target
from electrodynamics.targets.geometries import NanofiberGeometry
from electrodynamics.targets.momenta import AtRest


def build_config() -> SimulationConfig:
    u = LaserUnits.ti_sapphire()
    azimuthal_index = 1
    polarization, sigma = resolve_circular_polarization(azimuthal_index, "opposite")
    j_z = azimuthal_index + sigma

    waist_radius = 3.0 * u.lambda_0
    detector_z = 100.0 * u.lambda_0
    det_span = 15.0 * waist_radius

    pulse = LaserPulse(
        beam=LaguerreGaussBeam.from_a0(
            frequency=u.omega_0,
            a_0=30.0,
            polarization=polarization,
            waist_radius=waist_radius,
            radial_index=0,
            azimuthal_index=azimuthal_index,
            exact_paraxial=True,
        ),
        envelope=CosineSquaredPulse(phi_0=-5.0 * u.T_0, tau_0=5.0 * u.T_0),
    )

    placement = FixedPlacement(
        geometry=RectDetector(
            width=det_span, height=det_span, grid_size_x=32, grid_size_y=32
        ),
        distance=detector_z,
        reflection_angle=0.0,
        direction=1,
    )

    return SimulationConfig(
        name="nanofiber_hu2018",
        fields=pulse,
        target=Target(
            geometry=NanofiberGeometry(
                radius=0.5 * u.lambda_0,
                length=15.0 * u.lambda_0,
                num_particles=2048,
                skin_depth=0.0,
                z_start=0.0,
            ),
            momentum=AtRest(),
        ),
        stepper=LabTimeRK4(),
        time=TimeGrid.from_periods(0.0, 35.0, u.T_0, steps_per_period=100),
        observables=(
            Snapshots(times=(10.0 * u.T_0, 20.0 * u.T_0, 30.0 * u.T_0)),
            BeamOAMHistory(),
            Detector2D(placement=placement, frequency=u.omega_0),
            PointSpectrum(
                position=(0.5 * waist_radius, 0.0, detector_z),
                central_frequency=u.omega_0,
                window_fraction=1.0,
                num_frequencies=64,
                min_frequency=0.01 * u.omega_0,
            ),
        ),
        run=RunConfig(batch_size=2048, seed=42),
        metadata=(("j_z", j_z),),
    )
