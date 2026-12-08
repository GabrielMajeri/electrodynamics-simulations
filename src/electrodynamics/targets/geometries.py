from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np


def _sample_annulus_xy(
    generator: np.random.Generator, r_min: float, r_max: float, num_particles: int
) -> tuple[np.ndarray, np.ndarray]:
    "Uniformly samples 2D `(x, y)` coordinates in an annulus ``r_min <= r <= r_max``."
    radii = np.sqrt(generator.uniform(low=r_min**2, high=r_max**2, size=num_particles))
    angles = generator.uniform(low=0.0, high=2 * np.pi, size=num_particles)
    return radii * np.cos(angles), radii * np.sin(angles)


@dataclass(frozen=True)
class TargetGeometry(ABC):
    """Abstract base class for spatial particle target geometries."""

    type_name: ClassVar[str] = "TargetGeometry"

    num_particles: int

    def __post_init__(self) -> None:
        if self.num_particles < 1:
            raise ValueError(f"num_particles must be >= 1, got {self.num_particles}")

    @abstractmethod
    def sample_positions_3d(self, rng: np.random.Generator) -> np.ndarray:
        "Samples initial 3D spatial positions with shape ``(num_particles, 3)``."

    def characteristic_radius(self) -> float | None:
        "Returns representative transverse target radius, or ``None`` for point targets."
        return None

    def characteristic_thickness(self) -> float:
        "Returns longitudinal target thickness along the propagation axis."
        return 0.0


@dataclass(frozen=True)
class SingleElectronGeometry(TargetGeometry):
    """Single particle initialized at a deterministic 3D coordinate."""

    type_name: ClassVar[str] = "SingleElectronGeometry"

    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    num_particles: int = 1

    def __post_init__(self) -> None:
        if self.num_particles != 1:
            raise ValueError(
                f"SingleElectronGeometry requires num_particles == 1, got {self.num_particles}"
            )
        if len(self.position) != 3:
            raise ValueError(
                f"position must be a 3-tuple (x, y, z), got {self.position}"
            )

    def sample_positions_3d(self, rng: np.random.Generator) -> np.ndarray:
        _ = rng
        return np.asarray([self.position], dtype=np.float64)


@dataclass(frozen=True)
class DiskGeometry(TargetGeometry):
    """Uniformly sampled 2D disk in the x-y plane at ``z = z_center``."""

    type_name: ClassVar[str] = "DiskGeometry"

    radius: float
    num_particles: int
    z_center: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.radius <= 0.0:
            raise ValueError(f"radius must be positive, got {self.radius}")

    def sample_positions_3d(self, rng: np.random.Generator) -> np.ndarray:
        positions = np.zeros((self.num_particles, 3), dtype=np.float64)
        positions[:, 0], positions[:, 1] = _sample_annulus_xy(
            rng, 0.0, self.radius, self.num_particles
        )
        positions[:, 2] = self.z_center
        return positions

    def characteristic_radius(self) -> float:
        return self.radius


@dataclass(frozen=True)
class ThinSheetGeometry(TargetGeometry):
    """Thin circular electron sheet (flying mirror) centered at ``z = z_center``
    with optional longitudinal thickness and deterministic or random transverse sampling.
    """

    type_name: ClassVar[str] = "ThinSheetGeometry"

    radius: float
    num_particles: int
    z_center: float = 0.0
    thickness: float = 0.0
    sampling: Literal["polar-grid", "fibonacci", "random"] = "polar-grid"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.radius <= 0.0:
            raise ValueError(f"radius must be positive, got {self.radius}")
        if self.thickness < 0.0:
            raise ValueError(f"thickness must be non-negative, got {self.thickness}")
        if self.sampling not in ("polar-grid", "fibonacci", "random"):
            raise ValueError(
                f"Unknown sampling '{self.sampling}'. Choose 'polar-grid', 'fibonacci', or 'random'."
            )

    def sample_positions_3d(self, rng: np.random.Generator) -> np.ndarray:
        positions = np.zeros((self.num_particles, 3), dtype=np.float64)

        if self.sampling == "polar-grid":
            target_azimuthal = max(8, round(np.sqrt(2.0 * self.num_particles)))
            best_n_phi = 1
            min_diff = self.num_particles
            for candidate in range(1, self.num_particles + 1):
                if self.num_particles % candidate == 0:
                    diff = abs(candidate - target_azimuthal)
                    if diff < min_diff:
                        min_diff = diff
                        best_n_phi = candidate
            n_phi = best_n_phi
            n_r = self.num_particles // n_phi

            r_indices = np.arange(n_r, dtype=np.float64)
            phi_indices = np.arange(n_phi, dtype=np.float64)

            radii_1d = self.radius * np.sqrt((r_indices + 0.5) / n_r)
            angles_1d = (2.0 * np.pi * phi_indices) / n_phi

            r_grid, phi_grid = np.meshgrid(radii_1d, angles_1d, indexing="ij")
            radii = r_grid.reshape(-1)
            angles = phi_grid.reshape(-1)

            positions[:, 0] = radii * np.cos(angles)
            positions[:, 1] = radii * np.sin(angles)

        elif self.sampling == "fibonacci":
            indices = np.arange(self.num_particles, dtype=np.float64)
            golden_angle = np.pi * (3.0 - np.sqrt(5.0))
            radii = self.radius * np.sqrt((indices + 0.5) / self.num_particles)
            angles = indices * golden_angle
            positions[:, 0] = radii * np.cos(angles)
            positions[:, 1] = radii * np.sin(angles)

        else:  # "random"
            positions[:, 0], positions[:, 1] = _sample_annulus_xy(
                rng, 0.0, self.radius, self.num_particles
            )

        if self.thickness > 0.0:
            positions[:, 2] = rng.uniform(
                low=self.z_center - self.thickness / 2.0,
                high=self.z_center + self.thickness / 2.0,
                size=self.num_particles,
            )
        else:
            positions[:, 2] = self.z_center

        return positions

    def characteristic_radius(self) -> float:
        return self.radius

    def characteristic_thickness(self) -> float:
        return self.thickness


@dataclass(frozen=True)
class BallGeometry(TargetGeometry):
    """Uniformly sampled 3D sphere centered at the origin."""

    type_name: ClassVar[str] = "BallGeometry"

    radius: float
    num_particles: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.radius <= 0.0:
            raise ValueError(f"radius must be positive, got {self.radius}")

    def sample_positions_3d(self, rng: np.random.Generator) -> np.ndarray:
        random_vectors = rng.normal(size=(self.num_particles, 3))
        random_unit_vectors = random_vectors / np.expand_dims(
            np.linalg.vector_norm(random_vectors, axis=-1), axis=-1
        )
        random_radii = self.radius * rng.uniform(
            low=0.0, high=1.0, size=(self.num_particles, 1)
        ) ** (1.0 / 3.0)
        return random_radii * random_unit_vectors

    def characteristic_radius(self) -> float:
        return self.radius

    def characteristic_thickness(self) -> float:
        return 2.0 * self.radius


@dataclass(frozen=True)
class NanofiberGeometry(TargetGeometry):
    """Cylindrical nanofiber target along ``z in [z_start, z_start + length]``
    with optional surface skin layer (when ``skin_depth > 0``).
    """

    type_name: ClassVar[str] = "NanofiberGeometry"

    radius: float
    length: float
    num_particles: int
    skin_depth: float = 0.0
    z_start: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.radius <= 0.0:
            raise ValueError(f"radius must be positive, got {self.radius}")
        if self.length <= 0.0:
            raise ValueError(f"length must be positive, got {self.length}")
        if self.skin_depth < 0.0:
            raise ValueError(f"skin_depth must be non-negative, got {self.skin_depth}")

    def sample_positions_3d(self, rng: np.random.Generator) -> np.ndarray:
        positions = np.zeros((self.num_particles, 3), dtype=np.float64)
        r_min = (
            max(0.0, self.radius - self.skin_depth) if self.skin_depth > 0.0 else 0.0
        )
        positions[:, 0], positions[:, 1] = _sample_annulus_xy(
            rng, r_min, self.radius, self.num_particles
        )
        positions[:, 2] = rng.uniform(
            low=self.z_start, high=self.z_start + self.length, size=self.num_particles
        )
        return positions

    def characteristic_radius(self) -> float:
        return self.radius

    def characteristic_thickness(self) -> float:
        return self.length
