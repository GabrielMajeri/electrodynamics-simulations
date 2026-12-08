from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from electrodynamics.targets.geometries import TargetGeometry
from electrodynamics.targets.momenta import MomentumDistribution


def to_position_four_vectors(positions_3d: np.ndarray, ct: float = 0.0) -> np.ndarray:
    "Prepends the time coordinate ``ct`` to ``(N, 3)`` spatial positions to form ``(N, 4)`` 4-vectors."
    times = np.full((len(positions_3d), 1), ct, dtype=np.float64)
    return np.concatenate((times, positions_3d), axis=-1)


@dataclass(frozen=True)
class ParticleBunch:
    """Sampled initial 4-positions and 4-momenta for a particle target."""

    positions: np.ndarray
    momenta: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_particles(self) -> int:
        return len(self.positions)


@dataclass(frozen=True)
class Target:
    """Composable particle target pairing a ``TargetGeometry`` and ``MomentumDistribution``."""

    type_name: ClassVar[str] = "Target"

    geometry: TargetGeometry
    momentum: MomentumDistribution
    initial_ct: float = 0.0

    def sample(self, rng: np.random.Generator) -> ParticleBunch:
        pos_3d = self.geometry.sample_positions_3d(rng)
        positions = to_position_four_vectors(pos_3d, ct=self.initial_ct)
        momenta = self.momentum.sample_momenta_4d(self.geometry.num_particles, rng)
        return ParticleBunch(
            positions=positions,
            momenta=momenta,
            metadata={
                "num_particles": self.geometry.num_particles,
                "nominal_gamma": self.momentum.nominal_gamma,
                "characteristic_radius": self.geometry.characteristic_radius(),
                "characteristic_thickness": self.geometry.characteristic_thickness(),
            },
        )
