from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from math import cos, sin
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
import numpy as np

from electrodynamics.analysis.angular_momentum import (
    compute_particle_angular_momentum_z,
)
from electrodynamics.analysis.energy import (
    build_frequency_quadrature,
    compute_radial_photon_spectrum,
)
from electrodynamics.analysis.scaling import prepare_radial_spectrum_setup
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.detectors.grid import (
    DetectorGrid,
    project_fields_to_detector_frame,
)
from electrodynamics.detectors.placement import DetectorPlacement, FixedPlacement
from electrodynamics.dynamics.integrators import Stepper
from electrodynamics.dynamics.radiation import (
    compute_coherent_detector_fields_multifreq,
    compute_larmor_radiated_energy_step_source,
    compute_lienard_wiechert_components,
    compute_scattered_electric_and_magnetic_fields,
)
from electrodynamics.engine.config import SimulationContext, SimulationKinematics
from electrodynamics.io.run_store import RunStore
from electrodynamics.optics.beams import GaussianBeam, LaguerreGaussBeam
from electrodynamics.optics.fields import FieldSource, LaserPulse


def _default_observer_position(
    kinematics: SimulationKinematics,
    primary_placement: FixedPlacement | None,
) -> tuple[float, float, float]:
    if primary_placement is not None:
        dist = primary_placement.distance
        theta_re = (
            kinematics.theta_re_rad
            if primary_placement.reflection_angle is None
            else primary_placement.reflection_angle
        )
        direction = primary_placement.direction
        return (
            float(dist * sin(theta_re)),
            0.0,
            float(direction * dist * cos(theta_re)),
        )
    dist = 5000.0 * kinematics.laser_wavelength_au
    theta_re = kinematics.theta_re_rad
    return (
        float(dist * sin(theta_re)),
        0.0,
        float(-dist * cos(theta_re)),
    )


class PreparedObservable(ABC):
    """Runtime execution handle for an ``ObservableSpec`` inside ``SimulationEngine``."""

    name: str
    sharding: Literal["per_particle", "coherent"]
    records_history: bool = False

    def dynamic_inputs(self) -> tuple[jax.Array, ...]:
        return ()

    @abstractmethod
    def init_carry(self, batch_size: int) -> Any:
        "Returns zero-initialized device carry pytree for one particle batch."

    @abstractmethod
    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        "Per-timestep update inside ``jax.lax.scan`` returning ``(new_carry, step_output)``."

    def init_host_accumulator(self) -> Any:
        return None

    def merge_batch(
        self,
        acc: Any,
        batch_carry: Any,
        batch_step_outputs: list[Any],
    ) -> Any:
        _ = batch_step_outputs
        host_carry = jax.tree_util.tree_map(np.asarray, batch_carry)
        if acc is None:
            return host_carry
        return jax.tree_util.tree_map(lambda a, b: a + b, acc, host_carry)

    @abstractmethod
    def finalize_and_save(
        self,
        acc: Any,
        store: RunStore | None,
        ctx: SimulationContext,
    ) -> dict[str, Any]:
        "Post-processes accumulated results, optionally writes to ``store``, and returns host arrays."


@dataclass(frozen=True)
class ObservableSpec(ABC):
    """Serializable, immutable specification for a simulation measurement."""

    type_name: ClassVar[str] = "ObservableSpec"

    def resolve_spec(
        self,
        *,
        primary: LaserPulse,
        kinematics: SimulationKinematics,
        bunch_radius: float | None,
        bunch_thickness: float,
        primary_placement: FixedPlacement | None,
    ) -> ObservableSpec:
        _ = primary, kinematics, bunch_radius, bunch_thickness, primary_placement
        return self

    @abstractmethod
    def prepare(self, ctx: SimulationContext) -> PreparedObservable:
        "Builds a ``PreparedObservable`` runtime handle from the resolved context."


# ---------------------------------------------------------------------------
# 1. PointSpectrum
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PointSpectrum(ObservableSpec):
    """Coherent scattered electric & magnetic field frequency spectrum at a single point."""

    type_name: ClassVar[str] = "PointSpectrum"

    position: tuple[float, float, float] | None = None
    central_frequency: float | None = None
    window_fraction: float = 0.4
    num_frequencies: int = 256
    min_frequency: float | None = None
    start_time: float | None = None
    subtract_initial_drift: bool = True

    def resolve_spec(
        self,
        *,
        primary: LaserPulse,
        kinematics: SimulationKinematics,
        bunch_radius: float | None,
        bunch_thickness: float,
        primary_placement: FixedPlacement | None,
    ) -> PointSpectrum:
        _ = primary, bunch_radius, bunch_thickness
        pos = (
            self.position
            if self.position is not None
            else _default_observer_position(kinematics, primary_placement)
        )
        freq = (
            self.central_frequency
            if self.central_frequency is not None
            else kinematics.reflected_frequency_au
        )
        return replace(self, position=pos, central_frequency=float(freq))

    def prepare(self, ctx: SimulationContext) -> PreparedObservable:
        _ = ctx
        assert self.position is not None
        assert self.central_frequency is not None
        width = self.window_fraction * self.central_frequency
        freq_low = self.central_frequency - 0.5 * width
        if self.min_frequency is not None:
            freq_low = max(self.min_frequency, freq_low)
        freq_high = self.central_frequency + 0.5 * width
        freqs = np.linspace(
            freq_low,
            freq_high,
            self.num_frequencies,
            dtype=np.float64,
        )
        return _PreparedPointSpectrum(
            position_np=np.asarray(self.position, dtype=np.float64),
            frequencies_np=freqs,
            start_time=self.start_time,
            subtract_initial_drift=self.subtract_initial_drift,
        )


class _PreparedPointSpectrum(PreparedObservable):
    name = "spectrum"
    sharding = "coherent"
    records_history = False

    def __init__(
        self,
        position_np: np.ndarray,
        frequencies_np: np.ndarray,
        start_time: float | None,
        subtract_initial_drift: bool,
    ) -> None:
        self.position_np = position_np
        self.frequencies_np = frequencies_np
        self.start_time = start_time
        self.subtract_initial_drift = subtract_initial_drift
        self.position_jnp = jnp.asarray(position_np, dtype=jnp.float64)
        self.frequencies_jnp = jnp.asarray(frequencies_np, dtype=jnp.float64)

    def dynamic_inputs(self) -> tuple[jax.Array, ...]:
        return (self.position_jnp, self.frequencies_jnp)

    def init_carry(self, batch_size: int) -> Any:
        _ = batch_size
        n_f = len(self.frequencies_np)
        return (
            jnp.zeros((n_f, 3), dtype=jnp.complex128),
            jnp.zeros((n_f, 3), dtype=jnp.complex128),
        )

    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        _ = field_source
        spec_e, spec_b = carry
        obs_pos, freqs = dyn_inputs
        init_m = (
            init_mom if (self.subtract_initial_drift and has_initial_drift) else None
        )

        def eval_contrib() -> tuple[jax.Array, jax.Array]:
            dE, dB = jax.vmap(
                lambda w: compute_scattered_electric_and_magnetic_fields(
                    w,
                    pos,
                    mom,
                    init_pos,
                    obs_pos,
                    is_lab_time=stepper.is_lab_time,
                    initial_momentum=init_m,
                ),
                in_axes=0,
                out_axes=1,
            )(freqs)
            return jnp.sum(dE, axis=0), jnp.sum(dB, axis=0)

        if self.start_time is not None:
            current_time = pos[0, 0] / c
            dE, dB = jax.lax.cond(
                current_time >= self.start_time,
                eval_contrib,
                lambda: (jnp.zeros_like(spec_e), jnp.zeros_like(spec_b)),
            )
        else:
            dE, dB = eval_contrib()

        return (spec_e + dt * dE, spec_b + dt * dB), None

    def finalize_and_save(
        self, acc: Any, store: RunStore | None, ctx: SimulationContext
    ) -> dict[str, Any]:
        _ = ctx
        spec_e, spec_b = acc
        out = {
            "frequencies": self.frequencies_np,
            "position": self.position_np,
            "electric_field": np.asarray(spec_e),
            "magnetic_field": np.asarray(spec_b),
        }
        if store is not None:
            store.save_observable("spectrum", **out)
        return out


# ---------------------------------------------------------------------------
# 2. Detector2D
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Detector2D(ObservableSpec):
    """2D far-field scattered electromagnetic field & OAM density detector."""

    type_name: ClassVar[str] = "Detector2D"

    placement: DetectorPlacement
    frequency: float | None = None
    record_incoherent: bool = False
    start_time: float | None = None
    subtract_initial_drift: bool = True

    def resolve_spec(
        self,
        *,
        primary: LaserPulse,
        kinematics: SimulationKinematics,
        bunch_radius: float | None,
        bunch_thickness: float,
        primary_placement: FixedPlacement | None,
    ) -> Detector2D:
        _ = primary_placement
        resolved_placement = self.placement.resolve(
            pulse=primary,
            gamma=kinematics.gamma,
            bunch_radius=bunch_radius,
            bunch_thickness=bunch_thickness,
            reflection_angle=kinematics.theta_re_rad,
        )
        freq = (
            self.frequency
            if self.frequency is not None
            else kinematics.reflected_frequency_au
        )
        return replace(self, placement=resolved_placement, frequency=float(freq))

    def prepare(self, ctx: SimulationContext) -> PreparedObservable:
        assert isinstance(self.placement, FixedPlacement)
        assert self.frequency is not None
        theta_re = (
            ctx.kinematics.theta_re_rad
            if self.placement.reflection_angle is None
            else self.placement.reflection_angle
        )
        grid = self.placement.geometry.build_grid(
            distance=self.placement.distance,
            reflection_angle=theta_re,
            direction=self.placement.direction,
        )
        if self.record_incoherent:
            return _PreparedDetector2DPerParticle(
                placement=self.placement,
                grid=grid,
                frequency=self.frequency,
                reflection_angle=theta_re,
                start_time=self.start_time,
                subtract_initial_drift=self.subtract_initial_drift,
            )
        return _PreparedDetector2DCoherent(
            placement=self.placement,
            grid=grid,
            frequency=self.frequency,
            reflection_angle=theta_re,
            start_time=self.start_time,
            subtract_initial_drift=self.subtract_initial_drift,
        )


def _finalize_detector_2d(
    placement: FixedPlacement,
    grid: DetectorGrid,
    frequency: float,
    reflection_angle: float,
    e_lab_flat: np.ndarray,
    b_lab_flat: np.ndarray,
    incoherent_flat: np.ndarray | None,
    store: RunStore | None,
) -> dict[str, Any]:
    e_lab_2d = grid.reshape_to_grid(e_lab_flat)
    b_lab_2d = grid.reshape_to_grid(b_lab_flat)
    e_local_2d, b_local_2d = project_fields_to_detector_frame(
        e_lab_2d, b_lab_2d, reflection_angle=reflection_angle
    )
    dL_z = placement.geometry.compute_oam_spectral_density(grid, e_local_2d, frequency)
    out: dict[str, Any] = {
        "lab_positions": grid.lab_positions_flat,
        "local_coords_2d": grid.local_coords_2d,
        "area_weights_2d": grid.area_weights_2d,
        "normal_lab": grid.normal_lab,
        "normal_local": grid.normal_local,
        "electric_field": e_local_2d,
        "magnetic_field": b_local_2d,
        "electric_field_lab": e_lab_2d,
        "magnetic_field_lab": b_lab_2d,
        "dL_z": dL_z,
        "frequency": np.asarray(frequency, dtype=np.float64),
        "distance": np.asarray(placement.distance, dtype=np.float64),
        "reflection_angle": np.asarray(reflection_angle, dtype=np.float64),
        "direction": np.asarray(placement.direction, dtype=np.int64),
    }
    if incoherent_flat is not None:
        out["incoherent_intensity"] = grid.reshape_to_grid(incoherent_flat)
    if store is not None:
        store.save_observable("detector_2d", **out)
    return out


class _PreparedDetector2DCoherent(PreparedObservable):
    name = "detector_2d"
    sharding = "coherent"
    records_history = False

    def __init__(
        self,
        placement: FixedPlacement,
        grid: DetectorGrid,
        frequency: float,
        reflection_angle: float,
        start_time: float | None,
        subtract_initial_drift: bool,
    ) -> None:
        self.placement = placement
        self.grid = grid
        self.frequency = float(frequency)
        self.reflection_angle = float(reflection_angle)
        self.start_time = start_time
        self.subtract_initial_drift = subtract_initial_drift
        self.positions_jnp = jnp.asarray(grid.lab_positions_flat, dtype=jnp.float64)
        self.freq_jnp = jnp.asarray([self.frequency], dtype=jnp.float64)

    def dynamic_inputs(self) -> tuple[jax.Array, ...]:
        return (self.positions_jnp, self.freq_jnp)

    def init_carry(self, batch_size: int) -> Any:
        _ = batch_size
        n_pix = self.placement.geometry.num_pixels
        return (
            jnp.zeros((n_pix, 3), dtype=jnp.complex128),
            jnp.zeros((n_pix, 3), dtype=jnp.complex128),
        )

    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        _ = field_source
        det_e, det_b = carry
        det_pos, freq_arr = dyn_inputs
        init_m = (
            init_mom if (self.subtract_initial_drift and has_initial_drift) else None
        )

        def eval_contrib() -> tuple[jax.Array, jax.Array]:
            dE, dB = compute_coherent_detector_fields_multifreq(
                pos,
                mom,
                init_pos,
                det_pos,
                freq_arr,
                is_lab_time=stepper.is_lab_time,
                initial_momentum=init_m,
            )
            return dE[:, 0, :], dB[:, 0, :]

        if self.start_time is not None:
            current_time = pos[0, 0] / c
            dE, dB = jax.lax.cond(
                current_time >= self.start_time,
                eval_contrib,
                lambda: (jnp.zeros_like(det_e), jnp.zeros_like(det_b)),
            )
        else:
            dE, dB = eval_contrib()

        return (det_e + dt * dE, det_b + dt * dB), None

    def finalize_and_save(
        self, acc: Any, store: RunStore | None, ctx: SimulationContext
    ) -> dict[str, Any]:
        _ = ctx
        e_lab, b_lab = acc
        return _finalize_detector_2d(
            self.placement,
            self.grid,
            self.frequency,
            self.reflection_angle,
            np.asarray(e_lab),
            np.asarray(b_lab),
            None,
            store,
        )


class _PreparedDetector2DPerParticle(PreparedObservable):
    name = "detector_2d"
    sharding = "per_particle"
    records_history = False

    def __init__(
        self,
        placement: FixedPlacement,
        grid: DetectorGrid,
        frequency: float,
        reflection_angle: float,
        start_time: float | None,
        subtract_initial_drift: bool,
    ) -> None:
        self.placement = placement
        self.grid = grid
        self.frequency = float(frequency)
        self.reflection_angle = float(reflection_angle)
        self.start_time = start_time
        self.subtract_initial_drift = subtract_initial_drift
        self.positions_jnp = jnp.asarray(grid.lab_positions_flat, dtype=jnp.float64)

    def dynamic_inputs(self) -> tuple[jax.Array, ...]:
        return (self.positions_jnp,)

    def init_carry(self, batch_size: int) -> Any:
        n_pix = self.placement.geometry.num_pixels
        return (
            jnp.zeros((batch_size, n_pix, 3), dtype=jnp.complex128),
            jnp.zeros((batch_size, n_pix, 3), dtype=jnp.complex128),
        )

    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        _ = field_source
        det_e, det_b = carry
        (det_pos,) = dyn_inputs
        init_m = (
            init_mom if (self.subtract_initial_drift and has_initial_drift) else None
        )

        def eval_contrib() -> tuple[jax.Array, jax.Array]:
            return jax.vmap(
                lambda dp: compute_scattered_electric_and_magnetic_fields(
                    self.frequency,
                    pos,
                    mom,
                    init_pos,
                    dp,
                    is_lab_time=stepper.is_lab_time,
                    initial_momentum=init_m,
                ),
                in_axes=0,
                out_axes=1,
            )(det_pos)

        if self.start_time is not None:
            current_time = pos[0, 0] / c
            dE, dB = jax.lax.cond(
                current_time >= self.start_time,
                eval_contrib,
                lambda: (jnp.zeros_like(det_e), jnp.zeros_like(det_b)),
            )
        else:
            dE, dB = eval_contrib()

        return (det_e + dt * dE, det_b + dt * dB), None

    def init_host_accumulator(self) -> Any:
        n_pix = self.placement.geometry.num_pixels
        return (
            np.zeros((n_pix, 3), dtype=np.complex128),
            np.zeros((n_pix, 3), dtype=np.complex128),
            np.zeros((n_pix,), dtype=np.float64),
        )

    def merge_batch(
        self, acc: Any, batch_carry: Any, batch_step_outputs: list[Any]
    ) -> Any:
        _ = batch_step_outputs
        e_batch, b_batch = batch_carry
        e_np = np.asarray(e_batch)
        b_np = np.asarray(b_batch)
        acc_e, acc_b, acc_incoh = acc
        acc_e = acc_e + np.sum(e_np, axis=0)
        acc_b = acc_b + np.sum(b_np, axis=0)
        acc_incoh = acc_incoh + np.sum(np.abs(e_np) ** 2, axis=(0, 2))
        return (acc_e, acc_b, acc_incoh)

    def finalize_and_save(
        self, acc: Any, store: RunStore | None, ctx: SimulationContext
    ) -> dict[str, Any]:
        _ = ctx
        e_lab, b_lab, incoh = acc
        return _finalize_detector_2d(
            self.placement,
            self.grid,
            self.frequency,
            self.reflection_angle,
            e_lab,
            b_lab,
            incoh,
            store,
        )


# ---------------------------------------------------------------------------
# 3. DetectorMultifreq
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectorMultifreq(ObservableSpec):
    """Multi-frequency Gauss-Legendre Parseval energy quadrature on a 2D detector."""

    type_name: ClassVar[str] = "DetectorMultifreq"

    placement: DetectorPlacement | None = None
    central_frequency: float | None = None
    bandwidth_fraction: float = 0.6
    num_frequencies: int = 16
    start_time: float | None = None
    subtract_initial_drift: bool = True

    def resolve_spec(
        self,
        *,
        primary: LaserPulse,
        kinematics: SimulationKinematics,
        bunch_radius: float | None,
        bunch_thickness: float,
        primary_placement: FixedPlacement | None,
    ) -> DetectorMultifreq:
        if self.placement is not None:
            resolved_placement: DetectorPlacement = self.placement.resolve(
                pulse=primary,
                gamma=kinematics.gamma,
                bunch_radius=bunch_radius,
                bunch_thickness=bunch_thickness,
                reflection_angle=kinematics.theta_re_rad,
            )
        elif primary_placement is not None:
            resolved_placement = primary_placement
        else:
            raise ValueError(
                "DetectorMultifreq requires `placement` or an earlier Detector2D in `observables`."
            )
        freq = (
            self.central_frequency
            if self.central_frequency is not None
            else kinematics.reflected_frequency_au
        )
        return replace(
            self, placement=resolved_placement, central_frequency=float(freq)
        )

    def prepare(self, ctx: SimulationContext) -> PreparedObservable:
        assert isinstance(self.placement, FixedPlacement)
        assert self.central_frequency is not None
        theta_re = (
            ctx.kinematics.theta_re_rad
            if self.placement.reflection_angle is None
            else self.placement.reflection_angle
        )
        grid = self.placement.geometry.build_grid(
            distance=self.placement.distance,
            reflection_angle=theta_re,
            direction=self.placement.direction,
        )
        quad = build_frequency_quadrature(
            self.central_frequency,
            bandwidth_fraction=self.bandwidth_fraction,
            num_frequencies=self.num_frequencies,
        )
        return _PreparedDetectorMultifreq(
            placement=self.placement,
            grid=grid,
            frequencies=quad.frequencies,
            weights=quad.weights,
            reflection_angle=theta_re,
            start_time=self.start_time,
            subtract_initial_drift=self.subtract_initial_drift,
        )


class _PreparedDetectorMultifreq(PreparedObservable):
    name = "detector_multifreq"
    sharding = "coherent"
    records_history = False

    def __init__(
        self,
        placement: FixedPlacement,
        grid: DetectorGrid,
        frequencies: np.ndarray,
        weights: np.ndarray,
        reflection_angle: float,
        start_time: float | None,
        subtract_initial_drift: bool,
    ) -> None:
        self.placement = placement
        self.grid = grid
        self.frequencies_np = np.asarray(frequencies, dtype=np.float64)
        self.weights_np = np.asarray(weights, dtype=np.float64)
        self.reflection_angle = float(reflection_angle)
        self.start_time = start_time
        self.subtract_initial_drift = subtract_initial_drift
        self.positions_jnp = jnp.asarray(grid.lab_positions_flat, dtype=jnp.float64)
        self.frequencies_jnp = jnp.asarray(self.frequencies_np, dtype=jnp.float64)

    def dynamic_inputs(self) -> tuple[jax.Array, ...]:
        return (self.positions_jnp, self.frequencies_jnp)

    def init_carry(self, batch_size: int) -> Any:
        _ = batch_size
        n_pix = self.placement.geometry.num_pixels
        n_freq = len(self.frequencies_np)
        return (
            jnp.zeros((n_pix, n_freq, 3), dtype=jnp.complex128),
            jnp.zeros((n_pix, n_freq, 3), dtype=jnp.complex128),
        )

    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        _ = field_source
        mf_e, mf_b = carry
        det_pos, freqs = dyn_inputs
        init_m = (
            init_mom if (self.subtract_initial_drift and has_initial_drift) else None
        )

        def eval_contrib() -> tuple[jax.Array, jax.Array]:
            return compute_coherent_detector_fields_multifreq(
                pos,
                mom,
                init_pos,
                det_pos,
                freqs,
                is_lab_time=stepper.is_lab_time,
                initial_momentum=init_m,
            )

        if self.start_time is not None:
            current_time = pos[0, 0] / c
            dE, dB = jax.lax.cond(
                current_time >= self.start_time,
                eval_contrib,
                lambda: (jnp.zeros_like(mf_e), jnp.zeros_like(mf_b)),
            )
        else:
            dE, dB = eval_contrib()

        return (mf_e + dt * dE, mf_b + dt * dB), None

    def finalize_and_save(
        self, acc: Any, store: RunStore | None, ctx: SimulationContext
    ) -> dict[str, Any]:
        _ = ctx
        e_lab_flat, b_lab_flat = acc
        n1, n2 = self.grid.grid_shape
        n_f = len(self.frequencies_np)
        e_lab_3d = np.asarray(e_lab_flat).reshape(n1, n2, n_f, 3)
        b_lab_3d = np.asarray(b_lab_flat).reshape(n1, n2, n_f, 3)
        e_local, b_local = project_fields_to_detector_frame(
            e_lab_3d, b_lab_3d, reflection_angle=self.reflection_angle
        )
        out = {
            "frequencies": self.frequencies_np,
            "frequency_weights": self.weights_np,
            "local_coords_2d": self.grid.local_coords_2d,
            "area_weights_2d": self.grid.area_weights_2d,
            "normal_local": self.grid.normal_local,
            "electric_field": e_local,
            "magnetic_field": b_local,
            "reflection_angle": np.asarray(self.reflection_angle, dtype=np.float64),
            "direction": np.asarray(self.placement.direction, dtype=np.int64),
        }
        if store is not None:
            store.save_observable("detector_multifreq", **out)
        return out


# ---------------------------------------------------------------------------
# 4. RadialSpectrum
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RadialSpectrum(ObservableSpec):
    """Radially resolved photon-number spectrum along a 1D radial detector line."""

    type_name: ClassVar[str] = "RadialSpectrum"

    num_angles: int = 64
    max_angle_theta_star: float | None = None
    num_frequencies: int = 256
    min_omega_ratio: float | None = None
    max_omega_ratio: float | None = None
    azimuth_deg: float = 0.0
    distance: float | None = None
    max_radius: float | None = None
    reflection_angle: float | None = None
    direction: Literal[-1, 1] = -1
    start_time: float | None = None
    subtract_initial_drift: bool = True

    def resolve_spec(
        self,
        *,
        primary: LaserPulse,
        kinematics: SimulationKinematics,
        bunch_radius: float | None,
        bunch_thickness: float,
        primary_placement: FixedPlacement | None,
    ) -> RadialSpectrum:
        _ = primary, bunch_radius, bunch_thickness
        dist = (
            self.distance
            if self.distance is not None
            else (
                primary_placement.distance
                if primary_placement is not None
                else 5000.0 * kinematics.laser_wavelength_au
            )
        )
        max_rad = (
            self.max_radius
            if self.max_radius is not None
            else (
                primary_placement.geometry.transverse_extent()
                if primary_placement is not None
                else 50.0 * kinematics.laser_wavelength_au
            )
        )
        refl = (
            self.reflection_angle
            if self.reflection_angle is not None
            else (
                primary_placement.reflection_angle
                if primary_placement is not None
                and primary_placement.reflection_angle is not None
                else kinematics.theta_re_rad
            )
        )
        direction = (
            primary_placement.direction
            if primary_placement is not None
            else self.direction
        )
        return replace(
            self,
            distance=float(dist),
            max_radius=float(max_rad),
            reflection_angle=float(refl),
            direction=direction,
        )

    def prepare(self, ctx: SimulationContext) -> PreparedObservable:
        assert self.distance is not None
        assert self.max_radius is not None
        assert self.reflection_angle is not None
        beam = ctx.config.fields.primary_pulse().beam
        if not isinstance(beam, (GaussianBeam, LaguerreGaussBeam)):
            raise TypeError(
                f"RadialSpectrum requires GaussianBeam or LaguerreGaussBeam, got {type(beam).__name__}"
            )

        default_freqs = np.linspace(
            0.7 * ctx.kinematics.reflected_frequency_au,
            1.3 * ctx.kinematics.reflected_frequency_au,
            self.num_frequencies,
            dtype=np.float64,
        )
        setup = prepare_radial_spectrum_setup(
            beam,
            ctx.kinematics.gamma,
            detector_distance=self.distance,
            default_max_radius=self.max_radius,
            default_frequencies=default_freqs,
            incidence_angle=ctx.kinematics.incidence_angle_rad,
            reflection_angle=self.reflection_angle,
            direction=self.direction,
            enabled=True,
            num_angles=self.num_angles,
            max_angle_theta_star=self.max_angle_theta_star,
            num_frequencies=self.num_frequencies,
            min_omega_ratio=self.min_omega_ratio,
            max_omega_ratio=self.max_omega_ratio,
            azimuth_deg=self.azimuth_deg,
        )
        return _PreparedRadialSpectrum(
            setup=setup,
            azimuth_deg=self.azimuth_deg,
            reflection_angle=self.reflection_angle,
            start_time=self.start_time,
            subtract_initial_drift=self.subtract_initial_drift,
        )


class _PreparedRadialSpectrum(PreparedObservable):
    name = "radial_spectrum"
    sharding = "coherent"
    records_history = False

    def __init__(
        self,
        setup: Any,
        azimuth_deg: float,
        reflection_angle: float,
        start_time: float | None,
        subtract_initial_drift: bool,
    ) -> None:
        self.setup = setup
        self.azimuth_deg = float(azimuth_deg)
        self.reflection_angle = float(reflection_angle)
        self.start_time = start_time
        self.subtract_initial_drift = subtract_initial_drift
        self.positions_jnp = jnp.asarray(
            setup.radial_line.lab_positions, dtype=jnp.float64
        )
        self.frequencies_jnp = jnp.asarray(setup.frequencies, dtype=jnp.float64)

    def dynamic_inputs(self) -> tuple[jax.Array, ...]:
        return (self.positions_jnp, self.frequencies_jnp)

    def init_carry(self, batch_size: int) -> Any:
        _ = batch_size
        n_r = len(self.setup.radial_line.radii)
        n_f = len(self.setup.frequencies)
        return (
            jnp.zeros((n_r, n_f, 3), dtype=jnp.complex128),
            jnp.zeros((n_r, n_f, 3), dtype=jnp.complex128),
        )

    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        _ = field_source
        rad_e, rad_b = carry
        rad_pos, freqs = dyn_inputs
        init_m = (
            init_mom if (self.subtract_initial_drift and has_initial_drift) else None
        )

        def eval_contrib() -> tuple[jax.Array, jax.Array]:
            return compute_coherent_detector_fields_multifreq(
                pos,
                mom,
                init_pos,
                rad_pos,
                freqs,
                is_lab_time=stepper.is_lab_time,
                initial_momentum=init_m,
            )

        if self.start_time is not None:
            current_time = pos[0, 0] / c
            dE, dB = jax.lax.cond(
                current_time >= self.start_time,
                eval_contrib,
                lambda: (jnp.zeros_like(rad_e), jnp.zeros_like(rad_b)),
            )
        else:
            dE, dB = eval_contrib()

        return (rad_e + dt * dE, rad_b + dt * dB), None

    def finalize_and_save(
        self, acc: Any, store: RunStore | None, ctx: SimulationContext
    ) -> dict[str, Any]:
        _ = ctx
        e_lab, b_lab = acc
        res = compute_radial_photon_spectrum(
            np.asarray(e_lab),
            np.asarray(b_lab),
            radial_line=self.setup.radial_line,
            frequencies=self.setup.frequencies,
            omega_1=self.setup.omega_1,
            theta_star=self.setup.theta_star,
            reflection_angle=self.reflection_angle,
        )
        out = {
            "radii": res.radii,
            "angles_rad": res.angles_rad,
            "frequencies": res.frequencies,
            "electric_field": res.electric_field_local,
            "magnetic_field": res.magnetic_field_local,
            "d2U_domega_dA": res.d2U_domega_dA,
            "d2N_domega_dOmega": res.d2N_domega_dOmega,
            "dN_domega": res.dN_domega,
            "detector_distance": np.asarray(res.detector_distance, dtype=np.float64),
            "omega_1": np.asarray(res.omega_1, dtype=np.float64),
            "theta_star": np.asarray(res.theta_star, dtype=np.float64),
            "azimuth_deg": np.asarray(res.azimuth_deg, dtype=np.float64),
            "reflection_angle": np.asarray(self.reflection_angle, dtype=np.float64),
        }
        if store is not None:
            store.save_observable("radial_spectrum", **out)
        return out


# ---------------------------------------------------------------------------
# 5. LarmorEnergy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LarmorEnergy(ObservableSpec):
    """Per-particle relativistic Larmor radiated energy accumulator."""

    type_name: ClassVar[str] = "LarmorEnergy"

    def prepare(self, ctx: SimulationContext) -> PreparedObservable:
        _ = ctx
        return _PreparedLarmorEnergy(
            particle_mass=ctx.config.target.momentum.particle_mass
        )


class _PreparedLarmorEnergy(PreparedObservable):
    name = "larmor"
    sharding = "per_particle"
    records_history = False

    def __init__(self, particle_mass: float) -> None:
        self.particle_mass = float(particle_mass)
        self._batches: list[np.ndarray] = []

    def init_carry(self, batch_size: int) -> Any:
        return jnp.zeros((batch_size,), dtype=jnp.float64)

    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        _ = init_pos, init_mom, has_initial_drift, dyn_inputs
        dU = compute_larmor_radiated_energy_step_source(
            pos,
            mom,
            dt,
            field_source,
            force=stepper.force,
            is_lab_time=stepper.is_lab_time,
            particle_mass=self.particle_mass,
        )
        return carry + dU, None

    def init_host_accumulator(self) -> list[np.ndarray]:
        return []

    def merge_batch(
        self, acc: list[np.ndarray], batch_carry: Any, batch_step_outputs: list[Any]
    ) -> list[np.ndarray]:
        _ = batch_step_outputs
        acc.append(np.asarray(batch_carry))
        return acc

    def finalize_and_save(
        self, acc: list[np.ndarray], store: RunStore | None, ctx: SimulationContext
    ) -> dict[str, Any]:
        _ = ctx
        per_particle = (
            np.concatenate(acc, axis=0) if acc else np.zeros((0,), dtype=np.float64)
        )
        out = {
            "energy_per_particle": per_particle,
            "total_energy": np.asarray(float(np.sum(per_particle)), dtype=np.float64),
        }
        if store is not None:
            store.save_observable("larmor", **out)
        return out


# ---------------------------------------------------------------------------
# 6. BeamOAMHistory
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BeamOAMHistory(ObservableSpec):
    """Records total particle beam z-component orbital angular momentum at every time step."""

    type_name: ClassVar[str] = "BeamOAMHistory"

    def prepare(self, ctx: SimulationContext) -> PreparedObservable:
        return _PreparedBeamOAMHistory(
            start_time=ctx.config.time.start_time,
            dt=ctx.config.time.time_step,
        )


class _PreparedBeamOAMHistory(PreparedObservable):
    name = "oam_history"
    sharding = "coherent"
    records_history = True

    def __init__(self, start_time: float, dt: float) -> None:
        self.start_time = float(start_time)
        self.dt = float(dt)

    def init_carry(self, batch_size: int) -> Any:
        _ = batch_size
        return ()

    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        _ = dt, init_pos, init_mom, stepper, field_source, has_initial_drift, dyn_inputs
        lz_step = jnp.sum(compute_particle_angular_momentum_z(pos, mom))
        return carry, lz_step

    def init_host_accumulator(self) -> np.ndarray | None:
        return None

    def merge_batch(
        self, acc: Any, batch_carry: Any, batch_step_outputs: list[Any]
    ) -> np.ndarray:
        _ = batch_carry
        full_lz = np.concatenate([np.asarray(x) for x in batch_step_outputs], axis=0)
        if acc is None:
            return full_lz
        return acc + full_lz

    def finalize_and_save(
        self, acc: Any, store: RunStore | None, ctx: SimulationContext
    ) -> dict[str, Any]:
        _ = ctx
        lz_arr = np.asarray(acc, dtype=np.float64)
        times = (
            self.start_time + (np.arange(len(lz_arr), dtype=np.float64) + 1.0) * self.dt
        )
        out = {"times": times, "total_lz": lz_arr}
        if store is not None:
            store.save_observable("oam_history", **out)
        return out


# ---------------------------------------------------------------------------
# 7. Snapshots (handled across intervals by SimulationEngine)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Snapshots(ObservableSpec):
    """Records full particle ``(positions, momenta)`` at specified snapshot timestamps."""

    type_name: ClassVar[str] = "Snapshots"

    times: tuple[float, ...]

    def prepare(self, ctx: SimulationContext) -> PreparedObservable:
        _ = ctx
        return _PreparedSnapshots(self.times)


class _PreparedSnapshots(PreparedObservable):
    name = "snapshots"
    sharding = "per_particle"
    records_history = False

    def __init__(self, times: tuple[float, ...]) -> None:
        self.times = times

    def init_carry(self, batch_size: int) -> Any:
        _ = batch_size
        return ()

    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        _ = (
            pos,
            mom,
            dt,
            init_pos,
            init_mom,
            stepper,
            field_source,
            has_initial_drift,
            dyn_inputs,
        )
        return carry, None

    def finalize_and_save(
        self, acc: Any, store: RunStore | None, ctx: SimulationContext
    ) -> dict[str, Any]:
        _ = store, ctx
        return acc


# ---------------------------------------------------------------------------
# 8. TrajectoryRecorder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrajectoryRecorder(ObservableSpec):
    """Records per-step particle trajectories and Liénard-Wiechert kernel multipliers."""

    type_name: ClassVar[str] = "TrajectoryRecorder"

    observer_position: tuple[float, float, float] | None = None
    central_frequency: float | None = None
    include_second_order_terms: bool = True
    subtract_initial_drift: bool = False

    def resolve_spec(
        self,
        *,
        primary: LaserPulse,
        kinematics: SimulationKinematics,
        bunch_radius: float | None,
        bunch_thickness: float,
        primary_placement: FixedPlacement | None,
    ) -> TrajectoryRecorder:
        _ = primary, bunch_radius, bunch_thickness
        pos = (
            self.observer_position
            if self.observer_position is not None
            else _default_observer_position(kinematics, primary_placement)
        )
        freq = (
            self.central_frequency
            if self.central_frequency is not None
            else kinematics.reflected_frequency_au
        )
        return replace(self, observer_position=pos, central_frequency=float(freq))

    def prepare(self, ctx: SimulationContext) -> PreparedObservable:
        _ = ctx
        assert self.observer_position is not None
        assert self.central_frequency is not None
        return _PreparedTrajectoryRecorder(
            observer_position_np=np.asarray(self.observer_position, dtype=np.float64),
            central_frequency=self.central_frequency,
            include_second_order_terms=self.include_second_order_terms,
            subtract_initial_drift=self.subtract_initial_drift,
        )


class _PreparedTrajectoryRecorder(PreparedObservable):
    name = "trajectory"
    sharding = "per_particle"
    records_history = True

    def __init__(
        self,
        observer_position_np: np.ndarray,
        central_frequency: float,
        include_second_order_terms: bool,
        subtract_initial_drift: bool,
    ) -> None:
        self.observer_position_np = observer_position_np
        self.central_frequency = float(central_frequency)
        self.include_second_order_terms = include_second_order_terms
        self.subtract_initial_drift = subtract_initial_drift
        self.observer_jnp = jnp.asarray(observer_position_np, dtype=jnp.float64)

    def dynamic_inputs(self) -> tuple[jax.Array, ...]:
        return (self.observer_jnp,)

    def init_carry(self, batch_size: int) -> Any:
        _ = batch_size
        return ()

    def step(
        self,
        carry: Any,
        pos: jax.Array,
        mom: jax.Array,
        dt: float,
        init_pos: jax.Array,
        init_mom: jax.Array,
        stepper: Stepper,
        field_source: FieldSource,
        has_initial_drift: bool,
        dyn_inputs: tuple[jax.Array, ...],
    ) -> tuple[Any, Any]:
        _ = dt, field_source
        (obs_pos,) = dyn_inputs
        init_m = (
            init_mom if (self.subtract_initial_drift and has_initial_drift) else None
        )
        ret_time, det_time, e_terms, b_terms = compute_lienard_wiechert_components(
            self.central_frequency,
            pos,
            mom,
            init_pos,
            obs_pos,
            include_second_order_terms=self.include_second_order_terms,
            is_lab_time=stepper.is_lab_time,
            initial_momentum=init_m,
        )
        exponent = self.central_frequency * (ret_time[:, 0] + jnp.squeeze(det_time))
        return carry, (pos, mom, exponent, e_terms, b_terms)

    def init_host_accumulator(self) -> list[dict[str, np.ndarray]]:
        return []

    def merge_batch(
        self,
        acc: list[dict[str, np.ndarray]],
        batch_carry: Any,
        batch_step_outputs: list[Any],
    ) -> list[dict[str, np.ndarray]]:
        _ = batch_carry
        pos_list, mom_list, exp_list, e_list, b_list = [], [], [], [], []
        for interval_out in batch_step_outputs:
            p, m, ex, et, bt = interval_out
            pos_list.append(np.asarray(p))
            mom_list.append(np.asarray(m))
            exp_list.append(np.asarray(ex))
            e_list.append(np.asarray(et))
            b_list.append(np.asarray(bt))
        acc.append(
            {
                "positions": np.concatenate(pos_list, axis=0),
                "momenta": np.concatenate(mom_list, axis=0),
                "exponents": np.concatenate(exp_list, axis=0),
                "e_terms": np.concatenate(e_list, axis=0),
                "b_terms": np.concatenate(b_list, axis=0),
            }
        )
        return acc

    def finalize_and_save(
        self,
        acc: list[dict[str, np.ndarray]],
        store: RunStore | None,
        ctx: SimulationContext,
    ) -> dict[str, Any]:
        positions = np.concatenate([b["positions"] for b in acc], axis=1)
        momenta = np.concatenate([b["momenta"] for b in acc], axis=1)
        exponents = np.concatenate([b["exponents"] for b in acc], axis=1)
        e_terms = np.concatenate([b["e_terms"] for b in acc], axis=1)
        b_terms = np.concatenate([b["b_terms"] for b in acc], axis=1)

        if positions.shape[1] == 1:
            positions = positions[:, 0, :]
            momenta = momenta[:, 0, :]
            exponents = exponents[:, 0]
            e_terms = e_terms[:, 0, :]
            b_terms = b_terms[:, 0, :]

        timestamps = (
            ctx.config.time.start_time
            + (np.arange(positions.shape[0], dtype=np.float64) + 1.0)
            * ctx.config.time.time_step
        )

        out = {
            "timestamps": timestamps,
            "positions": positions,
            "momenta": momenta,
            "oscillatory_kernel_exponents": exponents,
            "electric_field_multipliers": e_terms,
            "magnetic_field_multipliers": b_terms,
            "observer_position": self.observer_position_np,
            "central_frequency": np.asarray(self.central_frequency, dtype=np.float64),
        }
        if store is not None:
            store.save_observable("trajectory", **out)
        return out
