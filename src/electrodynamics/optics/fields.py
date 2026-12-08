from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import cos, pi
from typing import ClassVar, Literal

import jax
import jax.numpy as jnp

from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.optics.beams import BeamProfile, EMField
from electrodynamics.optics.pulses import PulseEnvelope


class FieldSource(ABC):
    """Abstract electromagnetic field source evaluated at 4-positions ``(ct, x, y, z)``."""

    type_name: ClassVar[str] = "FieldSource"

    @abstractmethod
    def evaluate(self, position: jax.Array) -> EMField:
        "Evaluates Lorentz-unit ``(E, B_beam)`` at the given 4-positions."

    @abstractmethod
    def primary_pulse(self) -> LaserPulse:
        "Returns the primary laser pulse driving the interaction."


@dataclass(frozen=True)
class LaserPulse(FieldSource):
    """Unified pulsed laser source combining spatial profile, temporal envelope,
    axial propagation direction (``+1`` or ``-1``), focal shift, and oblique incidence angle.
    """

    type_name: ClassVar[str] = "LaserPulse"

    beam: BeamProfile
    envelope: PulseEnvelope
    direction: Literal[1, -1] = 1
    incidence_angle: float = 0.0
    focal_position: float = 0.0
    reference_position: float | None = None

    def __post_init__(self) -> None:
        if self.direction not in (1, -1):
            raise ValueError(f"direction must be +1 or -1, got {self.direction}")

    @property
    def effective_reference_position(self) -> float:
        return (
            self.focal_position
            if self.reference_position is None
            else self.reference_position
        )

    def primary_pulse(self) -> LaserPulse:
        return self

    def evaluate_envelope(self, position: jax.Array) -> jax.Array:
        """Computes scalar pulse envelope ``g(phi)`` at 4-positions ``(ct, x, y, z)``."""
        ct, x, _, z = position.T
        if self.incidence_angle == 0.0:
            z_proj = z
        else:
            z_proj = x * jnp.sin(self.incidence_angle) + z * jnp.cos(
                self.incidence_angle
            )
        phi = (ct - self.direction * (z_proj - self.effective_reference_position)) / c
        return self.envelope.evaluate(phi)

    def evaluate_unmodulated_beam(self, position: jax.Array) -> EMField:
        """Computes continuous-wave spatial beam fields accounting for ``direction``,
        ``focal_position``, and ``incidence_angle``.
        """
        s = self.direction
        theta = self.incidence_angle
        z_foc = self.focal_position

        if s == 1 and theta == 0.0 and z_foc == 0.0:
            return self.beam.evaluate_fields(position)

        ct, x, y, z = position.T
        z_shifted = z - z_foc

        if theta != 0.0:
            cos_t = jnp.cos(theta)
            sin_t = jnp.sin(theta)
            x_b = x * cos_t - z_shifted * sin_t
            y_b = y
            z_b = s * (x * sin_t + z_shifted * cos_t)
            pos_b = jnp.vstack((ct, x_b, y_b, z_b)).T

            em_b = self.beam.evaluate_fields(pos_b)
            E_b = em_b.electric_field
            B_b = em_b.magnetic_field

            # Flip longitudinal component when propagating along -z_b, then rotate from beam to lab frame
            E_b_x, E_b_y, E_b_z = E_b[:, 0], E_b[:, 1], s * E_b[:, 2]
            B_b_x, B_b_y, B_b_z = s * B_b[:, 0], s * B_b[:, 1], B_b[:, 2]

            E_x = E_b_x * cos_t + E_b_z * sin_t
            E_y = E_b_y
            E_z = -E_b_x * sin_t + E_b_z * cos_t

            B_x = B_b_x * cos_t + B_b_z * sin_t
            B_y = B_b_y
            B_z = -B_b_x * sin_t + B_b_z * cos_t

            return EMField(
                electric_field=jnp.vstack((E_x, E_y, E_z)).T,
                magnetic_field=jnp.vstack((B_x, B_y, B_z)).T,
            )

        # Axis-aligned directional case (theta == 0, s in {+1, -1}, optional z_foc)
        pos_prime = jnp.vstack((ct, x, y, s * z_shifted)).T
        em_prime = self.beam.evaluate_fields(pos_prime)
        E_p = em_prime.electric_field
        B_p = em_prime.magnetic_field
        E = jnp.vstack((E_p[:, 0], E_p[:, 1], s * E_p[:, 2])).T
        B = jnp.vstack((s * B_p[:, 0], s * B_p[:, 1], B_p[:, 2])).T
        return EMField(electric_field=E, magnetic_field=B)

    def evaluate(self, position: jax.Array) -> EMField:
        """Evaluates full modulated pulsed electromagnetic fields ``(E, B_beam)``."""
        modulation = jnp.expand_dims(self.evaluate_envelope(position), axis=-1)
        em_field = self.evaluate_unmodulated_beam(position)
        return EMField(
            electric_field=modulation * em_field.electric_field,
            magnetic_field=modulation * em_field.magnetic_field,
        )

    def incident_fluence(self) -> float:
        """Peak cycle-averaged laser fluence ``F_inc = (c / 8*pi) * E_0^2 * T_g``."""
        T_g = self.envelope.energy_integral()
        return float((c / (8.0 * pi)) * (self.beam.amplitude**2) * T_g)

    def incident_energy(
        self, aperture_radius: float | None = None, z_plane: float = 0.0
    ) -> float:
        """Analytically computes total incident pulse energy (in Hartree a.u.),
        or the fraction intercepted by a circular aperture of radius ``aperture_radius``
        on ``z = z_plane``.
        """
        transverse_integral = self.beam.transverse_power_integral()
        fluence = self.incident_fluence()

        if transverse_integral is None:
            if aperture_radius is None:
                raise ValueError(
                    "aperture_radius is required to compute finite energy for a PlaneWave."
                )
            if aperture_radius < 0.0:
                raise ValueError(
                    f"aperture_radius must be non-negative, got {aperture_radius}"
                )
            return float(
                fluence * pi * (aperture_radius**2) * cos(self.incidence_angle)
            )

        u_total = fluence * transverse_integral
        if aperture_radius is None:
            return float(u_total)

        frac = self.beam.interception_fraction(
            aperture_radius,
            z_plane=z_plane,
            incidence_angle=self.incidence_angle,
        )
        return float(u_total * frac)


@dataclass(frozen=True)
class FieldSuperposition(FieldSource):
    """Linear superposition of multiple ``LaserPulse`` sources."""

    type_name: ClassVar[str] = "FieldSuperposition"

    pulses: tuple[LaserPulse, ...]

    def __post_init__(self) -> None:
        if not self.pulses:
            raise ValueError("FieldSuperposition requires at least one LaserPulse")

    def primary_pulse(self) -> LaserPulse:
        return self.pulses[0]

    def evaluate(self, position: jax.Array) -> EMField:
        first = self.pulses[0].evaluate(position)

        total_e = first.electric_field
        total_b = first.magnetic_field

        for pulse in self.pulses[1:]:
            em = pulse.evaluate(position)
            total_e = total_e + em.electric_field
            total_b = total_b + em.magnetic_field

        return EMField(electric_field=total_e, magnetic_field=total_b)
