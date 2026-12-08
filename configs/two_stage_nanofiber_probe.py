"""Two-stage nanofiber helical microbunching + counter-propagating probe X-ray scattering."""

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
from electrodynamics.optics.fields import FieldSuperposition, LaserPulse
from electrodynamics.optics.polarization import (
    get_polarization_by_name,
    resolve_circular_polarization,
)
from electrodynamics.optics.pulses import CosineSquaredPulse, GaussianPulse
from electrodynamics.targets.bunch import Target
from electrodynamics.targets.geometries import NanofiberGeometry
from electrodynamics.targets.momenta import AtRest


def build_config() -> SimulationConfig:
    u = LaserUnits.ti_sapphire()
    azimuthal_index = 1
    drive_pol, sigma = resolve_circular_polarization(azimuthal_index, "same")
    j_z = azimuthal_index + sigma

    drive = LaserPulse(
        beam=LaguerreGaussBeam.from_a0(
            frequency=u.omega_0,
            a_0=30.0,
            polarization=drive_pol,
            waist_radius=3.0 * u.lambda_0,
            radial_index=0,
            azimuthal_index=azimuthal_index,
            exact_paraxial=True,
        ),
        envelope=CosineSquaredPulse(phi_0=-5.0 * u.T_0, tau_0=5.0 * u.T_0),
        direction=1,
    )

    probe_pol, _ = get_polarization_by_name("linear-x")
    probe = LaserPulse(
        beam=LaguerreGaussBeam.from_a0(
            frequency=u.omega_0,
            a_0=0.5,
            polarization=probe_pol,
            waist_radius=5.0 * u.lambda_0,
            radial_index=0,
            azimuthal_index=1,
            exact_paraxial=True,
        ),
        envelope=GaussianPulse(phi_0=27.0 * u.T_0, tau_0=4.0 * u.T_0),
        direction=-1,
        focal_position=0.0,
        reference_position=25.0 * u.lambda_0,
    )

    detector_z = 80.0 * u.lambda_0
    det_span = 10.0 * u.lambda_0
    omega_high = 2500.0 * u.omega_0
    placement = FixedPlacement(
        geometry=RectDetector(
            width=det_span, height=det_span, grid_size_x=32, grid_size_y=32
        ),
        distance=detector_z,
        reflection_angle=0.0,
        direction=1,
    )

    return SimulationConfig(
        name="two_stage_nanofiber_probe",
        fields=FieldSuperposition(pulses=(drive, probe)),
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
            Snapshots(times=(10.0 * u.T_0, 20.0 * u.T_0, 27.0 * u.T_0, 32.0 * u.T_0)),
            BeamOAMHistory(),
            Detector2D(
                placement=placement,
                frequency=omega_high,
                start_time=20.0 * u.T_0,
            ),
            PointSpectrum(
                position=(0.5 * u.lambda_0, 0.0, detector_z),
                central_frequency=omega_high,
                window_fraction=0.8,
                num_frequencies=64,
                min_frequency=0.1 * omega_high,
                start_time=20.0 * u.T_0,
            ),
        ),
        run=RunConfig(batch_size=2048, seed=42),
        metadata=(("j_z", j_z),),
    )
