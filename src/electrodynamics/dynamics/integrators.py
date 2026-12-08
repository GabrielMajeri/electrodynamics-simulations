from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import jax
import jax_dataclasses as jdc

from electrodynamics.dynamics.forces import ForceLaw, LorentzForce
from electrodynamics.optics.fields import FieldSource


def _rk4_step(
    previous_position: jax.Array,
    previous_momentum: jax.Array,
    time_step: float,
    deriv_fn: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
) -> tuple[jax.Array, jax.Array]:
    """Performs a single 4th-order Runge-Kutta step given a ``(pos, mom)`` derivative callable."""
    k1_pos, k1_mom = deriv_fn(previous_position, previous_momentum)
    k2_pos, k2_mom = deriv_fn(
        previous_position + (time_step / 2.0) * k1_pos,
        previous_momentum + (time_step / 2.0) * k1_mom,
    )
    k3_pos, k3_mom = deriv_fn(
        previous_position + (time_step / 2.0) * k2_pos,
        previous_momentum + (time_step / 2.0) * k2_mom,
    )
    k4_pos, k4_mom = deriv_fn(
        previous_position + time_step * k3_pos,
        previous_momentum + time_step * k3_mom,
    )

    new_position = previous_position + (time_step / 6.0) * (
        k1_pos + 2.0 * k2_pos + 2.0 * k3_pos + k4_pos
    )
    new_momentum = previous_momentum + (time_step / 6.0) * (
        k1_mom + 2.0 * k2_mom + 2.0 * k3_mom + k4_mom
    )
    return new_position, new_momentum


@dataclass(frozen=True)
class Stepper(ABC):
    """Abstract ODE stepper binding time parameterization (`is_lab_time`) and a `ForceLaw`."""

    type_name: ClassVar[str] = "Stepper"
    is_lab_time: ClassVar[bool]

    force: ForceLaw = field(default_factory=LorentzForce)

    @abstractmethod
    def derivatives(
        self, position: jax.Array, momentum: jax.Array, field_source: FieldSource
    ) -> tuple[jax.Array, jax.Array]:
        "Evaluates ``(d(position), d(momentum))`` for this stepper's time coordinate."

    def step(
        self,
        position: jax.Array,
        momentum: jax.Array,
        time_step: float,
        field_source: FieldSource,
    ) -> tuple[jax.Array, jax.Array]:
        "Advances ``(position, momentum)`` by ``time_step``."
        return _rk4_step(
            position,
            momentum,
            time_step,
            lambda pos, mom: self.derivatives(pos, mom, field_source),
        )


@dataclass(frozen=True)
class LabTimeRK4(Stepper):
    """4th-order Runge-Kutta stepper integrating directly in laboratory time ``t``."""

    type_name: ClassVar[str] = "LabTimeRK4"
    is_lab_time: ClassVar[bool] = True

    def derivatives(
        self, position: jax.Array, momentum: jax.Array, field_source: FieldSource
    ) -> tuple[jax.Array, jax.Array]:
        em = field_source.evaluate(position)
        return self.force.lab_time_derivatives(
            position, momentum, em.electric_field, em.magnetic_field
        )


@dataclass(frozen=True)
class ProperTimeRK4(Stepper):
    """4th-order Runge-Kutta stepper integrating in particle proper time ``tau``."""

    type_name: ClassVar[str] = "ProperTimeRK4"
    is_lab_time: ClassVar[bool] = False

    def derivatives(
        self, position: jax.Array, momentum: jax.Array, field_source: FieldSource
    ) -> tuple[jax.Array, jax.Array]:
        em = field_source.evaluate(position)
        return self.force.proper_time_derivatives(
            position, momentum, em.electric_field, em.magnetic_field
        )


@jdc.jit
def rk4_step_jit(
    position: jax.Array,
    momentum: jax.Array,
    time_step: float,
    stepper: jdc.Static[Stepper],
    field_source: jdc.Static[FieldSource],
) -> tuple[jax.Array, jax.Array]:
    """JIT-compiled wrapper executing one ``Stepper.step`` under ``field_source``."""
    return stepper.step(position, momentum, time_step, field_source)
