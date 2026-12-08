from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import jax
import numpy as np

if TYPE_CHECKING:
    from electrodynamics.detectors.geometries import DetectorGeometry

ArrayT = TypeVar("ArrayT", np.ndarray, jax.Array)


@dataclass(frozen=True)
class DetectorGrid:
    """Unified detector geometry, local coordinates, area quadrature weights,
    and outward surface normal vectors for rectangular or disk detectors.
    """

    parameters: DetectorGeometry | Any
    lab_positions_flat: np.ndarray
    local_coords_2d: np.ndarray
    area_weights_2d: np.ndarray
    normal_lab: np.ndarray
    normal_local: np.ndarray

    @property
    def is_polar(self) -> bool:
        "Returns True if the detector uses polar ``(r, phi)`` disk discretization."
        if hasattr(self.parameters, "is_polar"):
            return bool(self.parameters.is_polar)
        return hasattr(self.parameters, "radius")

    @property
    def grid_shape(self) -> tuple[int, int]:
        "Returns the 2D ``(N1, N2)`` shape of the detector grid."
        return (self.local_coords_2d.shape[0], self.local_coords_2d.shape[1])

    def reshape_to_grid(self, array: ArrayT) -> ArrayT:
        "Reshapes a flattened ``(N1 * N2, ...)`` array into ``(N1, N2, ...)``."
        return self.parameters.reshape_to_grid(array)


@dataclass(frozen=True)
class RadialLineGrid:
    """1D radial line of detector points from the beam axis out to ``max_radius``."""

    radii: np.ndarray
    angles_rad: np.ndarray
    distance: float
    azimuth_rad: float
    lab_positions: np.ndarray
    local_coords: np.ndarray
    normal_lab: np.ndarray
    normal_local: np.ndarray


def circular_aperture_mask(local_coords_2d: np.ndarray, radius: float) -> np.ndarray:
    """Returns a boolean mask selecting detector pixels within ``hypot(x', y') <= radius``."""
    if radius < 0.0:
        raise ValueError(f"Aperture radius must be non-negative, got {radius}")
    return np.hypot(local_coords_2d[..., 0], local_coords_2d[..., 1]) <= radius


def _local_xy_to_detector_coords(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    distance: float,
    reflection_angle: float = 0.0,
    direction: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transforms local transverse detector coordinates ``(grid_x, grid_y)`` into
    ``(lab_positions, local_coords, normal_lab, normal_local)``.
    """
    if direction not in (-1, 1):
        raise ValueError(f"``direction`` must be -1 or 1, got {direction}")

    dist = abs(distance)
    grid_z = np.full_like(grid_x, direction * dist)
    local_coords = np.stack((grid_x, grid_y, grid_z), axis=-1)
    normal_local = np.array([0.0, 0.0, float(direction)], dtype=np.float64)

    if np.isclose(reflection_angle, 0.0):
        return local_coords, local_coords, normal_local.copy(), normal_local

    cos_r = np.cos(reflection_angle)
    sin_r = np.sin(reflection_angle)
    lab_x = dist * sin_r + grid_x * cos_r
    lab_y = grid_y
    if direction == -1:
        lab_z = -dist * cos_r + grid_x * sin_r
        normal_lab = np.array([sin_r, 0.0, -cos_r], dtype=np.float64)
    else:
        lab_z = dist * cos_r - grid_x * sin_r
        normal_lab = np.array([sin_r, 0.0, cos_r], dtype=np.float64)

    lab_coords = np.stack((lab_x, lab_y, lab_z), axis=-1)
    return lab_coords, local_coords, normal_lab, normal_local


def project_fields_to_detector_frame(
    electric_field: np.ndarray,
    magnetic_field: np.ndarray,
    reflection_angle: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Projects 3D laboratory electric and magnetic field vectors onto the local
    coordinate frame of the reflected-beam detector:
      ``e_x' = (cos(theta_re), 0, sin(theta_re))``,
      ``e_y' = (0, 1, 0)``,
      ``e_z' = (-sin(theta_re), 0, cos(theta_re))``.
    """
    if np.isclose(reflection_angle, 0.0):
        return electric_field, magnetic_field

    cos_r = np.cos(reflection_angle)
    sin_r = np.sin(reflection_angle)

    E_xp = electric_field[..., 0] * cos_r + electric_field[..., 2] * sin_r
    E_yp = electric_field[..., 1]
    E_zp = -electric_field[..., 0] * sin_r + electric_field[..., 2] * cos_r

    B_xp = magnetic_field[..., 0] * cos_r + magnetic_field[..., 2] * sin_r
    B_yp = magnetic_field[..., 1]
    B_zp = -magnetic_field[..., 0] * sin_r + magnetic_field[..., 2] * cos_r

    return (
        np.stack((E_xp, E_yp, E_zp), axis=-1),
        np.stack((B_xp, B_yp, B_zp), axis=-1),
    )
