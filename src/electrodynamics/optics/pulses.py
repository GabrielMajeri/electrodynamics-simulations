from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import pi, sqrt
from typing import ClassVar

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np


@jdc.jit
def gaussian_envelope(
    phi: jax.Array, phi_0: jdc.Static[float], tau_0: jdc.Static[float]
) -> jax.Array:
    s = (phi - phi_0) / tau_0
    return jnp.exp(-jnp.square(s))


@jdc.jit
def gaussian_envelope_with_flat_peak(
    phi: jax.Array,
    phi_0: jdc.Static[float],
    tau_0: jdc.Static[float],
    peak_duration_periods: jdc.Static[int],
) -> jax.Array:
    s1 = (phi - phi_0) / tau_0
    s2 = (phi - peak_duration_periods * tau_0 - phi_0) / tau_0
    return jnp.where(
        phi < phi_0,
        jnp.exp(-jnp.square(s1)),
        jnp.where(
            phi < phi_0 + peak_duration_periods * tau_0, 1.0, jnp.exp(-jnp.square(s2))
        ),
    )


@jdc.jit
def cosine_squared_envelope(
    phi: jax.Array, phi_0: jdc.Static[float], tau_0: jdc.Static[float]
) -> jax.Array:
    """Cosine-squared temporal envelope:
    ``g(phi) = cos^2(pi * (phi - phi_0) / (2 * tau_0))`` for ``|phi - phi_0| <= tau_0``, else 0.
    """
    arg = (jnp.pi * (phi - phi_0)) / (2.0 * tau_0)
    in_pulse = jnp.abs(phi - phi_0) <= tau_0
    return jnp.where(in_pulse, jnp.square(jnp.cos(arg)), 0.0)


@dataclass(frozen=True)
class PulseEnvelope(ABC):
    """Abstract base class for temporal laser pulse envelopes ``g(phi)``."""

    type_name: ClassVar[str] = "PulseEnvelope"

    @abstractmethod
    def evaluate(self, phi: jax.Array) -> jax.Array:
        "Evaluates scalar envelope modulation ``g(phi)`` in JAX."

    @abstractmethod
    def evaluate_numpy(self, phi: np.ndarray) -> np.ndarray:
        "Evaluates scalar envelope modulation ``g(phi)`` in NumPy."

    @abstractmethod
    def energy_integral(self) -> float:
        "Exact temporal energy integral ``T_g = int_{-inf}^{inf} g(phi)^2 d phi``."

    @abstractmethod
    def effective_duration(self) -> float:
        "Representative full temporal duration (used for interaction-length estimates)."

    @abstractmethod
    def sample_window(self) -> tuple[float, float]:
        "Finite time-offset window ``[phi_min, phi_max]`` capturing >99.99% of pulse energy."


@dataclass(frozen=True)
class ConstantEnvelope(PulseEnvelope):
    """Unmodulated continuous-wave envelope ``g(phi) = 1``."""

    type_name: ClassVar[str] = "ConstantEnvelope"
    duration: float = 0.0

    def evaluate(self, phi: jax.Array) -> jax.Array:
        return jnp.ones_like(phi)

    def evaluate_numpy(self, phi: np.ndarray) -> np.ndarray:
        return np.ones_like(phi, dtype=np.float64)

    def energy_integral(self) -> float:
        return self.duration

    def effective_duration(self) -> float:
        return self.duration

    def sample_window(self) -> tuple[float, float]:
        half = 0.5 * self.duration
        return (-half, half)


@dataclass(frozen=True)
class GaussianPulse(PulseEnvelope):
    """Gaussian temporal envelope ``exp(-((phi - phi_0) / tau_0)^2)``."""

    type_name: ClassVar[str] = "GaussianPulse"

    phi_0: float
    tau_0: float

    def __post_init__(self) -> None:
        if self.tau_0 <= 0.0:
            raise ValueError(f"tau_0 must be positive, got {self.tau_0}")

    def evaluate(self, phi: jax.Array) -> jax.Array:
        return gaussian_envelope(phi, self.phi_0, self.tau_0)

    def evaluate_numpy(self, phi: np.ndarray) -> np.ndarray:
        s = (phi - self.phi_0) / self.tau_0
        return np.exp(-(s**2))

    def energy_integral(self) -> float:
        return self.tau_0 * sqrt(pi / 2.0)

    def effective_duration(self) -> float:
        return 2.0 * self.tau_0

    def sample_window(self) -> tuple[float, float]:
        return (self.phi_0 - 3.5 * self.tau_0, self.phi_0 + 3.5 * self.tau_0)


@dataclass(frozen=True)
class CosineSquaredPulse(PulseEnvelope):
    """Cosine-squared envelope ``cos^2(pi*(phi - phi_0)/(2*tau_0))`` on ``|phi - phi_0| <= tau_0``."""

    type_name: ClassVar[str] = "CosineSquaredPulse"

    phi_0: float
    tau_0: float

    def __post_init__(self) -> None:
        if self.tau_0 <= 0.0:
            raise ValueError(f"tau_0 must be positive, got {self.tau_0}")

    def evaluate(self, phi: jax.Array) -> jax.Array:
        return cosine_squared_envelope(phi, self.phi_0, self.tau_0)

    def evaluate_numpy(self, phi: np.ndarray) -> np.ndarray:
        arg = (np.pi * (phi - self.phi_0)) / (2.0 * self.tau_0)
        return np.where(np.abs(phi - self.phi_0) <= self.tau_0, np.cos(arg) ** 2, 0.0)

    def energy_integral(self) -> float:
        return 0.75 * self.tau_0

    def effective_duration(self) -> float:
        return 2.0 * self.tau_0

    def sample_window(self) -> tuple[float, float]:
        return (self.phi_0 - self.tau_0, self.phi_0 + self.tau_0)


@dataclass(frozen=True)
class FlatTopGaussianPulse(PulseEnvelope):
    """Gaussian rise/fall wings (``tau_0``) around a flat peak of ``peak_duration_periods * tau_0``."""

    type_name: ClassVar[str] = "FlatTopGaussianPulse"

    phi_0: float
    tau_0: float
    peak_duration_periods: int

    def __post_init__(self) -> None:
        if self.tau_0 <= 0.0:
            raise ValueError(f"tau_0 must be positive, got {self.tau_0}")
        if self.peak_duration_periods < 0:
            raise ValueError(
                f"peak_duration_periods must be >= 0, got {self.peak_duration_periods}"
            )

    def evaluate(self, phi: jax.Array) -> jax.Array:
        return gaussian_envelope_with_flat_peak(
            phi, self.phi_0, self.tau_0, self.peak_duration_periods
        )

    def evaluate_numpy(self, phi: np.ndarray) -> np.ndarray:
        s1 = (phi - self.phi_0) / self.tau_0
        s2 = (phi - self.peak_duration_periods * self.tau_0 - self.phi_0) / self.tau_0
        return np.where(
            phi < self.phi_0,
            np.exp(-(s1**2)),
            np.where(
                phi < self.phi_0 + self.peak_duration_periods * self.tau_0,
                1.0,
                np.exp(-(s2**2)),
            ),
        )

    def energy_integral(self) -> float:
        return self.tau_0 * sqrt(pi / 2.0) + self.peak_duration_periods * self.tau_0

    def effective_duration(self) -> float:
        return (2.0 + float(self.peak_duration_periods)) * self.tau_0

    def sample_window(self) -> tuple[float, float]:
        return (
            self.phi_0 - 3.5 * self.tau_0,
            self.phi_0 + (self.peak_duration_periods + 3.5) * self.tau_0,
        )
