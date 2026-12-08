from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Literal, TypeVar, cast

import jax
import numpy as np

from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.detectors.grid import (
    DetectorGrid,
    RadialLineGrid,
    _local_xy_to_detector_coords,
)

ArrayT = TypeVar("ArrayT", np.ndarray, jax.Array)
type DetectorShape = Literal["rect", "disk"]
type RadialSampling = Literal["gauss-legendre", "uniform", "equal-area"]


def _trapezoid_weights_1d(length: float, num_points: int) -> np.ndarray:
    """Computes 1D composite trapezoidal quadrature weights across ``[-L/2, +L/2]``:
    - ``w_0 = w_N = L / (2 * (N - 1))``,
    - ``w_i = L / (N - 1)`` for ``i = 1, ..., N-2``.
    """
    if num_points < 1:
        raise ValueError(f"Grid size `num_points` must be >= 1, got {num_points}")
    if num_points == 1:
        return np.array([length], dtype=np.float64)
    step = length / (num_points - 1)
    weights = np.full(num_points, step, dtype=np.float64)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return weights


def compute_cartesian_oam_spectral_density(
    detector_positions: np.ndarray, electric_field: np.ndarray, omega: float
) -> np.ndarray:
    """Computes laboratory-frame ``d^2 L_z / (d omega dA)`` on a Cartesian ``(Nx, Ny, 3)``
    detector grid using finite differences after factoring out spherical carrier phase.
    """
    assert detector_positions.ndim == 3 and detector_positions.shape[-1] == 3
    assert electric_field.ndim == 3 and electric_field.shape[-1] == 3

    dx: float = (detector_positions[1, 0, 0] - detector_positions[0, 0, 0]).item()
    dy: float = (detector_positions[0, 1, 1] - detector_positions[0, 0, 1]).item()

    r_det = np.linalg.norm(detector_positions, axis=-1, keepdims=True)
    r_center = float(
        r_det[detector_positions.shape[0] // 2, detector_positions.shape[1] // 2, 0]
    )
    spherical_phase = np.exp(-1j * (omega / c) * (r_det - r_center))
    smooth_field = electric_field * spherical_phase

    electric_field_dx, electric_field_dy = cast(
        tuple[np.ndarray, np.ndarray],
        np.gradient(smooth_field[:, :, :], dx, dy, axis=(0, 1)),
    )

    dL_z = np.zeros(detector_positions.shape[:2], dtype=np.complex128)
    for i in range(3):
        dL_z += (
            np.conjugate(smooth_field[:, :, i])
            / (1j * omega)
            * (
                detector_positions[:, :, 0] * electric_field_dy[:, :, i]
                - detector_positions[:, :, 1] * electric_field_dx[:, :, i]
            )
        )

    dL_z *= c
    return dL_z


def compute_polar_oam_spectral_density(
    detector_positions: np.ndarray, electric_field: np.ndarray, omega: float
) -> np.ndarray:
    """Computes laboratory-frame ``d^2 L_z / (d omega dA)`` on a centered polar disk
    grid ``(Nr, Nphi, 3)`` using exact 1D FFT spectral differentiation along ``phi``.
    """
    if detector_positions.ndim != 3 or detector_positions.shape[-1] != 3:
        raise ValueError(
            f"detector_positions must have shape (Nr, Nphi, 3), got {detector_positions.shape}"
        )
    if electric_field.shape != detector_positions.shape:
        raise ValueError(
            f"electric_field shape {electric_field.shape} must match detector_positions shape {detector_positions.shape}"
        )

    n_phi = electric_field.shape[1]
    m = np.fft.fftfreq(n_phi, d=1.0 / n_phi)
    if n_phi % 2 == 0:
        m[n_phi // 2] = 0.0

    dE_dphi = np.fft.ifft(
        1j * m[None, :, None] * np.fft.fft(electric_field, axis=1), axis=1
    )
    return (c / (1j * omega)) * np.sum(np.conjugate(electric_field) * dE_dphi, axis=-1)


@dataclass(frozen=True)
class DetectorGeometry(ABC):
    """Abstract base class for 2D transverse far-field detector discretizations."""

    type_name: ClassVar[str] = "DetectorGeometry"

    @property
    @abstractmethod
    def is_polar(self) -> bool:
        "True for polar ``(r, phi)`` disk grids; False for Cartesian grids."

    @property
    @abstractmethod
    def grid_shape(self) -> tuple[int, int]:
        "2D pixel grid shape ``(N1, N2)``."

    @property
    def num_pixels(self) -> int:
        n1, n2 = self.grid_shape
        return n1 * n2

    @abstractmethod
    def transverse_extent(self) -> float:
        "Representative half-span (radius or max half-width) in atomic units."

    @abstractmethod
    def reshape_to_grid(self, array: ArrayT) -> ArrayT:
        "Reshapes flattened ``(num_pixels, ...)`` detector array to ``(*grid_shape, ...)``."

    @abstractmethod
    def create_xy_grid(self) -> tuple[np.ndarray, np.ndarray]:
        "Returns 2D local ``(grid_x, grid_y)`` coordinate arrays."

    @abstractmethod
    def area_weights(self) -> np.ndarray:
        "Returns 2D area quadrature weights ``dA`` matching ``grid_shape``."

    @abstractmethod
    def compute_oam_spectral_density(
        self, grid: DetectorGrid, electric_field: np.ndarray, omega: float
    ) -> np.ndarray:
        "Computes ``d^2 L_z / (d omega dA)`` on this detector geometry."

    def build_grid(
        self,
        distance: float,
        reflection_angle: float = 0.0,
        direction: int = -1,
    ) -> DetectorGrid:
        """Builds a complete ``DetectorGrid`` (lab positions, local coords, area weights,
        and outward surface normals) at ``distance`` and ``reflection_angle``.
        """
        if direction not in (-1, 1):
            raise ValueError(f"direction must be -1 or 1, got {direction}")
        if distance <= 0.0:
            raise ValueError(f"distance must be positive, got {distance}")

        area_weights_2d = self.area_weights()
        grid_x, grid_y = self.create_xy_grid()
        lab_coords, local_coords_2d, normal_lab, normal_local = (
            _local_xy_to_detector_coords(
                grid_x,
                grid_y,
                distance=distance,
                reflection_angle=reflection_angle,
                direction=direction,
            )
        )
        return DetectorGrid(
            parameters=self,
            lab_positions_flat=lab_coords.reshape(-1, 3),
            local_coords_2d=local_coords_2d,
            area_weights_2d=area_weights_2d,
            normal_lab=normal_lab,
            normal_local=normal_local,
        )


@dataclass(frozen=True)
class RectDetector(DetectorGeometry):
    """Rectangular Cartesian pixel detector of dimensions ``width x height``."""

    type_name: ClassVar[str] = "RectDetector"

    width: float
    height: float
    grid_size_x: int
    grid_size_y: int

    @property
    def is_polar(self) -> bool:
        return False

    @property
    def grid_shape(self) -> tuple[int, int]:
        return (self.grid_size_x, self.grid_size_y)

    def transverse_extent(self) -> float:
        return 0.5 * max(self.width, self.height)

    def reshape_to_grid(self, array: ArrayT) -> ArrayT:
        return array.reshape(self.grid_size_x, self.grid_size_y, *array.shape[1:])

    def create_xy_grid(self) -> tuple[np.ndarray, np.ndarray]:
        xs = np.linspace(-self.width / 2.0, self.width / 2.0, self.grid_size_x)
        ys = np.linspace(-self.height / 2.0, self.height / 2.0, self.grid_size_y)
        return np.meshgrid(xs, ys, indexing="ij")

    def area_weights(self) -> np.ndarray:
        wx = _trapezoid_weights_1d(self.width, self.grid_size_x)
        wy = _trapezoid_weights_1d(self.height, self.grid_size_y)
        return np.outer(wx, wy)

    def compute_oam_spectral_density(
        self, grid: DetectorGrid, electric_field: np.ndarray, omega: float
    ) -> np.ndarray:
        expected = (*self.grid_shape, 3)
        if electric_field.shape != expected:
            raise ValueError(
                f"electric_field shape {electric_field.shape} must match {expected}"
            )
        return compute_cartesian_oam_spectral_density(
            grid.local_coords_2d, electric_field, omega
        )


@dataclass(frozen=True)
class DiskDetector(DetectorGeometry):
    """Circular/disk detector discretized in polar coordinates ``(r, phi)``."""

    type_name: ClassVar[str] = "DiskDetector"

    radius: float
    num_radial: int
    num_azimuthal: int
    radial_sampling: RadialSampling = "gauss-legendre"

    @property
    def is_polar(self) -> bool:
        return True

    @property
    def grid_shape(self) -> tuple[int, int]:
        return (self.num_radial, self.num_azimuthal)

    def transverse_extent(self) -> float:
        return self.radius

    def reshape_to_grid(self, array: ArrayT) -> ArrayT:
        return array.reshape(self.num_radial, self.num_azimuthal, *array.shape[1:])

    def radial_quadrature(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Computes 1D radial nodes, Jacobian-included radial weights ``r * dr``,
        and uniform azimuthal angles in ``[0, 2*pi)``.
        """
        return compute_disk_radial_quadrature(self)

    def create_xy_grid(self) -> tuple[np.ndarray, np.ndarray]:
        radii_1d, _, angles_1d = compute_disk_radial_quadrature(self)
        r_grid, phi_grid = np.meshgrid(radii_1d, angles_1d, indexing="ij")
        return r_grid * np.cos(phi_grid), r_grid * np.sin(phi_grid)

    def area_weights(self) -> np.ndarray:
        _, radial_weights_1d, _ = compute_disk_radial_quadrature(self)
        dphi = (2.0 * np.pi) / self.num_azimuthal
        return np.broadcast_to(
            radial_weights_1d[:, None] * dphi,
            (self.num_radial, self.num_azimuthal),
        ).copy()

    def compute_oam_spectral_density(
        self, grid: DetectorGrid, electric_field: np.ndarray, omega: float
    ) -> np.ndarray:
        expected = (*self.grid_shape, 3)
        if electric_field.shape != expected:
            raise ValueError(
                f"electric_field shape {electric_field.shape} must match {expected}"
            )
        return compute_polar_oam_spectral_density(
            grid.local_coords_2d, electric_field, omega
        )


@dataclass(frozen=True)
class RadialLineDetector:
    """1D radial line detector specification from ``r = 0`` to ``max_radius``."""

    type_name: ClassVar[str] = "RadialLineDetector"

    max_radius: float
    num_angles: int
    azimuth_rad: float = 0.0

    def __post_init__(self) -> None:
        if self.max_radius <= 0.0:
            raise ValueError(f"`max_radius` must be positive, got {self.max_radius}")
        if self.num_angles < 2:
            raise ValueError(f"`num_angles` must be >= 2, got {self.num_angles}")

    def build_line(
        self,
        distance: float,
        reflection_angle: float = 0.0,
        direction: int = -1,
    ) -> RadialLineGrid:
        if distance <= 0.0:
            raise ValueError(f"distance must be positive, got {distance}")
        radii = np.linspace(
            0.0, float(self.max_radius), self.num_angles, dtype=np.float64
        )
        angles_rad = np.arctan2(radii, float(distance))
        grid_x = radii * np.cos(self.azimuth_rad)
        grid_y = radii * np.sin(self.azimuth_rad)
        lab_positions, local_coords, normal_lab, normal_local = (
            _local_xy_to_detector_coords(
                grid_x,
                grid_y,
                distance=distance,
                reflection_angle=reflection_angle,
                direction=direction,
            )
        )
        return RadialLineGrid(
            radii=radii,
            angles_rad=angles_rad,
            distance=float(distance),
            azimuth_rad=float(self.azimuth_rad),
            lab_positions=lab_positions,
            local_coords=local_coords,
            normal_lab=normal_lab,
            normal_local=normal_local,
        )


def compute_disk_radial_quadrature(
    parameters: DiskDetector,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes numerical quadrature grid parameters ``(radii_1d, radial_weights_1d, angles_1d)``
    for a circular (disk) detector with ``num_radial`` radial nodes and ``num_azimuthal`` azimuthal nodes.

    The radial quadrature weights include the Jacobian factor ``r * dr``.
    """
    if parameters.radius <= 0.0:
        raise ValueError(f"Disk radius must be positive, got {parameters.radius}")

    if parameters.num_radial < 1 or parameters.num_azimuthal < 1:
        raise ValueError(
            f"`num_radial` and `num_azimuthal` must be >= 1, got ({parameters.num_radial}, {parameters.num_azimuthal})"
        )

    n_r = parameters.num_radial
    n_phi = parameters.num_azimuthal
    radius = parameters.radius
    angles_1d = (2.0 * np.pi * np.arange(n_phi, dtype=np.float64)) / n_phi

    if parameters.radial_sampling == "gauss-legendre":
        xi, w_gl = np.polynomial.legendre.leggauss(n_r)
        radii_1d = 0.5 * radius * (xi + 1.0)
        radial_weights_1d = 0.5 * radius * radii_1d * w_gl

    elif parameters.radial_sampling == "uniform":
        dr = radius / n_r
        radii_1d = (np.arange(n_r, dtype=np.float64) + 0.5) * dr
        radial_weights_1d = radii_1d * dr

    elif parameters.radial_sampling == "equal-area":
        radii_1d = radius * np.sqrt((np.arange(n_r, dtype=np.float64) + 0.5) / n_r)
        radial_weights_1d = np.full(n_r, 0.5 * (radius**2) / n_r, dtype=np.float64)

    else:
        raise ValueError(
            f"Unknown radial_sampling '{parameters.radial_sampling}'. "
            "Choose 'gauss-legendre', 'uniform', or 'equal-area'."
        )

    return radii_1d, radial_weights_1d, angles_1d


def create_detector_geometry(
    shape: DetectorShape,
    span: float,
    grid_size: int = 64,
    num_radial: int | None = None,
    num_azimuthal: int | None = None,
    radial_sampling: RadialSampling = "gauss-legendre",
) -> DetectorGeometry:
    """Creates ``RectDetector`` or ``DiskDetector`` from a common transverse span
    (width/height for ``'rect'``, diameter ``2 * radius`` for ``'disk'``).
    """
    if span <= 0.0:
        raise ValueError(f"Detector span must be positive, got {span}")

    if shape == "rect":
        return RectDetector(
            width=span,
            height=span,
            grid_size_x=grid_size,
            grid_size_y=grid_size,
        )

    if shape == "disk":
        n_r = num_radial if num_radial is not None else max(8, grid_size // 2)
        n_phi = num_azimuthal if num_azimuthal is not None else grid_size
        return DiskDetector(
            radius=span / 2.0,
            num_radial=n_r,
            num_azimuthal=n_phi,
            radial_sampling=radial_sampling,
        )

    raise ValueError(f"Unknown detector shape '{shape}'. Choose 'rect' or 'disk'.")
