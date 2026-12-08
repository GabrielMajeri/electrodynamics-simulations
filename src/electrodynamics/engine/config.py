from __future__ import annotations

from dataclasses import dataclass, replace
from math import pi, sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

from electrodynamics.constants import BOHR_RADIUS_M, DEFAULT_LASER_FREQUENCY
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.dynamics.integrators import Stepper
from electrodynamics.dynamics.radiation import (
    compute_doppler_shift_factor,
    compute_relativistic_reflection_parameters,
)
from electrodynamics.optics.beams import GaussianBeam, LaguerreGaussBeam
from electrodynamics.optics.fields import FieldSource
from electrodynamics.targets.bunch import Target

if TYPE_CHECKING:
    from electrodynamics.engine.observables import ObservableSpec


@dataclass(frozen=True)
class LaserUnits:
    """Convenience unit helper expressing spatial/temporal scales relative to a reference laser."""

    omega_0: float = DEFAULT_LASER_FREQUENCY

    @property
    def lambda_0(self) -> float:
        "Laser wavelength in atomic units."
        return (2.0 * pi * c) / self.omega_0

    @property
    def T_0(self) -> float:
        "Laser optical period in atomic units."
        return (2.0 * pi) / self.omega_0

    @property
    def k_0(self) -> float:
        "Vacuum wavenumber in atomic units."
        return self.omega_0 / c

    @classmethod
    def ti_sapphire(cls) -> Self:
        "Standard 800 nm Ti:Sapphire laser (``omega_0 = 0.057`` a.u.)."
        return cls(omega_0=DEFAULT_LASER_FREQUENCY)

    @classmethod
    def from_wavelength_nm(cls, wavelength_nm: float) -> Self:
        wavelength_au = (wavelength_nm * 1e-9) / BOHR_RADIUS_M
        return cls(omega_0=(2.0 * pi * c) / wavelength_au)


@dataclass(frozen=True)
class TimeGrid:
    """Discrete time-stepping schedule for trajectory integration."""

    type_name: ClassVar[str] = "TimeGrid"

    start_time: float
    end_time: float
    time_step: float
    include_endpoint: bool = False

    def __post_init__(self) -> None:
        if self.time_step <= 0.0:
            raise ValueError(f"time_step must be positive, got {self.time_step}")
        if self.end_time < self.start_time:
            raise ValueError(
                f"end_time ({self.end_time}) must be >= start_time ({self.start_time})"
            )

    @classmethod
    def from_periods(
        cls,
        start_periods: float,
        end_periods: float,
        period: float,
        steps_per_period: int,
        *,
        include_endpoint: bool = False,
    ) -> Self:
        if steps_per_period < 1:
            raise ValueError(f"steps_per_period must be >= 1, got {steps_per_period}")
        return cls(
            start_time=start_periods * period,
            end_time=end_periods * period,
            time_step=period / steps_per_period,
            include_endpoint=include_endpoint,
        )

    @property
    def num_steps(self) -> int:
        span = (self.end_time - self.start_time) / self.time_step
        if self.include_endpoint:
            return int(span) + 1
        return max(1, round(span))

    def split_at_snapshots(
        self, snapshot_times: tuple[float, ...]
    ) -> tuple[list[float], list[int]]:
        """Splits integration into contiguous step intervals ending at each snapshot
        timestamp strictly inside ``(start_time, end_time)``, plus final ``end_time``.
        """
        valid_targets = sorted(
            {
                float(t)
                for t in snapshot_times
                if self.start_time < float(t) < self.end_time
            }
        )
        all_targets = [*valid_targets, self.end_time]

        if not valid_targets:
            return [self.end_time], [self.num_steps]

        step_counts: list[int] = []
        actual_times: list[float] = []
        t_cur = self.start_time
        for idx, t_target in enumerate(all_targets):
            is_last = idx == len(all_targets) - 1
            raw_steps = (t_target - t_cur) / self.time_step
            if is_last and self.include_endpoint:
                n_steps = max(1, int(raw_steps) + 1)
            else:
                n_steps = max(1, round(raw_steps))
            t_cur += n_steps * self.time_step
            step_counts.append(n_steps)
            actual_times.append(t_cur)
        return actual_times, step_counts


@dataclass(frozen=True)
class RunConfig:
    """Execution, batching, sharding, and output persistence settings."""

    type_name: ClassVar[str] = "RunConfig"

    batch_size: int = 1024
    seed: int = 42
    run_tag: str = ""
    overwrite: bool = False
    overwrite_run_tag: str = "latest"
    runs_root: Path = Path("runs")
    device: Literal["cuda", "cpu"] = "cuda"
    physical_electrons: float | None = None
    physical_bunch_charge_pc: float | None = None

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if (
            self.physical_electrons is not None
            and self.physical_bunch_charge_pc is not None
        ):
            raise ValueError(
                "Specify at most one of physical_electrons or physical_bunch_charge_pc."
            )


@dataclass(frozen=True)
class SimulationKinematics:
    """Derived laser-target interaction kinematics for a ``SimulationConfig``."""

    type_name: ClassVar[str] = "SimulationKinematics"

    gamma: float
    beta: float
    incidence_angle_rad: float
    theta_in_prime_rad: float
    theta_re_rad: float
    doppler_factor: float
    dressed_doppler_factor: float
    profile_tilt_angle_rad: float
    laser_frequency_au: float
    laser_wavelength_au: float
    laser_period_au: float
    reflected_frequency_au: float
    reflected_wavelength_au: float
    dressed_reflected_frequency_au: float


def compute_simulation_kinematics(
    fields: FieldSource, target: Target
) -> SimulationKinematics:
    """Computes derived reflection angles and Doppler-upshifted frequencies."""
    from math import factorial

    primary = fields.primary_pulse()
    beam = primary.beam
    gamma = target.momentum.nominal_gamma
    beta = sqrt(max(0.0, 1.0 - 1.0 / (gamma**2))) if gamma > 1.0 else 0.0
    theta_in = primary.incidence_angle

    theta_in_prime, theta_re, doppler_kin, tilt = (
        compute_relativistic_reflection_parameters(gamma, theta_in)
    )
    if isinstance(beam, LaguerreGaussBeam):
        p, l = beam.radial_index, abs(beam.azimuthal_index)
        a_peak = beam.a_0 * sqrt(2.0 * factorial(p) / factorial(p + l))
        a_rms = a_peak / sqrt(2.0)
    else:
        a_rms = beam.a_0 / sqrt(2.0)

    dressed_doppler = compute_doppler_shift_factor(
        gamma,
        a_0=a_rms,
        incidence_angle=theta_in,
    )
    omega_0 = beam.frequency
    lambda_0 = beam.wavelength
    period_0 = beam.period
    omega_1 = omega_0 * doppler_kin
    lambda_1 = lambda_0 / doppler_kin

    return SimulationKinematics(
        gamma=float(gamma),
        beta=float(beta),
        incidence_angle_rad=float(theta_in),
        theta_in_prime_rad=float(theta_in_prime),
        theta_re_rad=float(theta_re),
        doppler_factor=float(doppler_kin),
        dressed_doppler_factor=float(dressed_doppler),
        profile_tilt_angle_rad=float(tilt),
        laser_frequency_au=float(omega_0),
        laser_wavelength_au=float(lambda_0),
        laser_period_au=float(period_0),
        reflected_frequency_au=float(omega_1),
        reflected_wavelength_au=float(lambda_1),
        dressed_reflected_frequency_au=float(omega_0 * dressed_doppler),
    )


@dataclass(frozen=True)
class SimulationContext:
    """Resolved execution context passed to observables during preparation and saving."""

    config: SimulationConfig
    kinematics: SimulationKinematics
    is_lab_time: bool
    has_initial_drift: bool
    primary_detector_placement: Any | None = None


@dataclass(frozen=True)
class SimulationConfig:
    """Complete self-contained specification for a relativistic electrodynamics simulation."""

    type_name: ClassVar[str] = "SimulationConfig"

    name: str
    fields: FieldSource
    target: Target
    stepper: Stepper
    time: TimeGrid
    observables: tuple[ObservableSpec, ...] = ()
    run: RunConfig = RunConfig()
    metadata: tuple[tuple[str, Any], ...] = ()

    def resolve(self) -> tuple[SimulationConfig, SimulationContext]:
        """Resolves dynamic placements and frequency defaults into a canonical concrete config."""
        kinematics = compute_simulation_kinematics(self.fields, self.target)
        primary = self.fields.primary_pulse()
        bunch_radius = self.target.geometry.characteristic_radius()
        bunch_thickness = self.target.geometry.characteristic_thickness()

        resolved_obs: list[Any] = []
        primary_placement = None

        # First pass: resolve Detector2D placements so downstream observables
        # (DetectorMultifreq, RadialSpectrum, PointSpectrum) can inherit auto-placement.
        for obs in self.observables:
            resolved = obs.resolve_spec(
                primary=primary,
                kinematics=kinematics,
                bunch_radius=bunch_radius,
                bunch_thickness=bunch_thickness,
                primary_placement=primary_placement,
            )
            if (
                primary_placement is None
                and getattr(resolved, "placement", None) is not None
            ):
                primary_placement = resolved.placement  # pyright: ignore[reportAttributeAccessIssue]
            resolved_obs.append(resolved)

        resolved_cfg = replace(self, observables=tuple(resolved_obs))
        ctx = SimulationContext(
            config=resolved_cfg,
            kinematics=kinematics,
            is_lab_time=self.stepper.is_lab_time,
            has_initial_drift=self.target.momentum.has_initial_drift,
            primary_detector_placement=primary_placement,
        )
        return resolved_cfg, ctx

    def check_regime_validity(self) -> Any | None:
        """Evaluates physical/numerical regime warnings when beam is Gaussian/LG."""
        from electrodynamics.analysis.regime import check_regime_validity

        primary = self.fields.primary_pulse()
        beam = primary.beam
        if not isinstance(beam, (GaussianBeam, LaguerreGaussBeam)):
            return None

        kinematics = compute_simulation_kinematics(self.fields, self.target)
        det_dist = None
        for obs in self.observables:
            pl = getattr(obs, "placement", None)
            if pl is not None and hasattr(pl, "distance"):
                det_dist = float(pl.distance)
                break

        steps_per_period = max(1, round(beam.period / self.time.time_step))
        return check_regime_validity(
            beam,
            kinematics.gamma,
            pulse_parameters=primary.envelope,
            incidence_angle=primary.incidence_angle,
            bunch_radius=self.target.geometry.characteristic_radius(),
            bunch_thickness=self.target.geometry.characteristic_thickness(),
            num_electrons=self.target.geometry.num_particles,
            steps_per_period=steps_per_period,
            detector_distance=det_dist,
        )
