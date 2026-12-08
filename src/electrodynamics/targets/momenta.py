from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import sqrt
from typing import ClassVar, Self

import numpy as np

from electrodynamics.constants import ELECTRON_MASS
from electrodynamics.constants import SPEED_OF_LIGHT as c


@dataclass(frozen=True)
class MomentumDistribution(ABC):
    """Abstract base class for initial 4-momentum distributions ``u^mu = (gamma m c, gamma m v)``."""

    type_name: ClassVar[str] = "MomentumDistribution"

    particle_mass: float = ELECTRON_MASS

    def __post_init__(self) -> None:
        if self.particle_mass <= 0.0:
            raise ValueError(
                f"particle_mass must be positive, got {self.particle_mass}"
            )

    @abstractmethod
    def sample_momenta_4d(
        self, num_particles: int, rng: np.random.Generator
    ) -> np.ndarray:
        "Samples initial 4-momenta with shape ``(num_particles, 4)``."

    @property
    @abstractmethod
    def nominal_gamma(self) -> float:
        "Representative relativistic Lorentz factor of the bunch."

    @property
    def has_initial_drift(self) -> bool:
        "Whether particles start with nonzero drift (``nominal_gamma > 1.0``)."
        return self.nominal_gamma > 1.0


@dataclass(frozen=True)
class AtRest(MomentumDistribution):
    """Particles initially at rest in the laboratory frame: ``u^mu = (m*c, 0, 0, 0)``."""

    type_name: ClassVar[str] = "AtRest"

    def sample_momenta_4d(
        self, num_particles: int, rng: np.random.Generator
    ) -> np.ndarray:
        _ = rng
        momenta = np.zeros((num_particles, 4), dtype=np.float64)
        momenta[:, 0] = self.particle_mass * c
        return momenta

    @property
    def nominal_gamma(self) -> float:
        return 1.0


@dataclass(frozen=True)
class MonoenergeticBeam(MomentumDistribution):
    """Monoenergetic relativistic beam moving along ``direction`` (default ``-z``)."""

    type_name: ClassVar[str] = "MonoenergeticBeam"

    gamma: float = 1.0
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.gamma < 1.0:
            raise ValueError(f"gamma must be >= 1.0, got {self.gamma}")
        if len(self.direction) != 3:
            raise ValueError(f"direction must be a 3-tuple, got {self.direction}")
        norm = float(np.linalg.norm(np.asarray(self.direction, dtype=np.float64)))
        if norm <= 0.0:
            raise ValueError("direction vector must be non-zero")

    @classmethod
    def from_beta(
        cls,
        beta: float,
        direction: tuple[float, float, float] = (0.0, 0.0, -1.0),
        particle_mass: float = ELECTRON_MASS,
    ) -> Self:
        if not (0.0 <= abs(beta) < 1.0):
            raise ValueError(f"|beta| must be in [0, 1), got {beta}")
        gamma = 1.0 / sqrt(1.0 - beta**2)
        return cls(particle_mass=particle_mass, gamma=gamma, direction=direction)

    def sample_momenta_4d(
        self, num_particles: int, rng: np.random.Generator
    ) -> np.ndarray:
        _ = rng
        momenta = np.zeros((num_particles, 4), dtype=np.float64)
        dir_arr = np.asarray(self.direction, dtype=np.float64)
        unit_dir = dir_arr / np.linalg.norm(dir_arr)
        momenta[:, 0] = self.gamma * self.particle_mass * c
        momenta[:, 1:] = sqrt(self.gamma**2 - 1.0) * self.particle_mass * c * unit_dir
        return momenta

    @property
    def nominal_gamma(self) -> float:
        return self.gamma
