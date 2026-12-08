from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp

from electrodynamics.constants import (
    ELECTRON_CHARGE,
    ELECTRON_MASS,
)
from electrodynamics.constants import (
    SPEED_OF_LIGHT as c,
)


@dataclass(frozen=True)
class ForceLaw(ABC):
    """Abstract force law governing particle equations of motion in EM fields."""

    type_name: ClassVar[str] = "ForceLaw"

    charge_to_mass_ratio: float = ELECTRON_CHARGE / ELECTRON_MASS

    @abstractmethod
    def proper_time_derivatives(
        self,
        position: jax.Array,
        momentum: jax.Array,
        electric_field: jax.Array,
        magnetic_field: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        "Returns proper-time derivatives ``(dx^mu / dtau, du^mu / dtau)``."

    @abstractmethod
    def lab_time_derivatives(
        self,
        position: jax.Array,
        momentum: jax.Array,
        electric_field: jax.Array,
        magnetic_field: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        "Returns laboratory-time derivatives ``(dx^mu / dt, du^mu / dt)``."


@dataclass(frozen=True)
class LorentzForce(ForceLaw):
    """Covariant relativistic Lorentz force (without radiation reaction).

    Expects ``magnetic_field = B_Gauss / c`` (the Lorentz-force normalization from ``optics``).
    """

    type_name: ClassVar[str] = "LorentzForce"

    def proper_time_derivatives(
        self,
        position: jax.Array,
        momentum: jax.Array,
        electric_field: jax.Array,
        magnetic_field: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        _ = position
        u0, u1, u2, u3 = momentum.T
        E_x, E_y, E_z = electric_field.T
        B_x, B_y, B_z = magnetic_field.T

        du0 = u1 * E_x / c + u2 * E_y / c + u3 * E_z / c
        du1 = u0 * E_x / c + u2 * B_z - u3 * B_y
        du2 = u0 * E_y / c - u1 * B_z + u3 * B_x
        du3 = u0 * E_z / c + u1 * B_y - u2 * B_x

        d_momentum = self.charge_to_mass_ratio * jnp.array((du0, du1, du2, du3)).T
        return momentum, d_momentum

    def lab_time_derivatives(
        self,
        position: jax.Array,
        momentum: jax.Array,
        electric_field: jax.Array,
        magnetic_field: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        _ = position
        u0 = momentum[..., 0:1]
        u = momentum[..., 1:4]

        gamma = u0 / c
        v = u / gamma
        v_cross_B = jnp.cross(v, magnetic_field)

        du = self.charge_to_mass_ratio * (electric_field + v_cross_B)
        du0 = (self.charge_to_mass_ratio / c) * jnp.sum(
            v * electric_field, axis=-1, keepdims=True
        )

        d_momentum = jnp.concatenate([du0, du], axis=-1)
        d_position = jnp.concatenate([jnp.full_like(u0, c), v], axis=-1)
        return d_position, d_momentum
