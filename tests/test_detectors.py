import math

import numpy as np
import pytest
from scipy.special import eval_genlaguerre

from electrodynamics.analysis.angular_momentum import compute_oam_per_photon
from electrodynamics.constants import SPEED_OF_LIGHT
from electrodynamics.detectors import (
    DetectorGeometry,
    DiskDetector,
    FixedPlacement,
    RadialLineDetector,
    RectDetector,
)


def _lg_field_on_grid(
    x: np.ndarray, y: np.ndarray, r_det: np.ndarray, omega: float, p: int, l: int
) -> np.ndarray:
    waist = 4.0
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    abs_l = abs(l)
    norm = (
        math.sqrt(2.0 * math.factorial(p) / (math.pi * math.factorial(p + abs_l)))
        / waist
    )
    xi = 2.0 * (r / waist) ** 2
    u = (
        norm
        * ((math.sqrt(2.0) * r / waist) ** abs_l)
        * eval_genlaguerre(p, abs_l, xi)
        * np.exp(-(r**2) / (waist**2))
        * np.exp(1j * l * phi)
        * np.exp(1j * (omega / SPEED_OF_LIGHT) * r_det)
    )
    field = np.zeros((*x.shape, 3), dtype=np.complex128)
    field[..., 0] = u
    return field


@pytest.mark.parametrize(
    ("detector", "tol"),
    [
        (RectDetector(width=30.0, height=30.0, grid_size_x=128, grid_size_y=128), 2e-2),
        (
            DiskDetector(
                radius=25.0,
                num_radial=40,
                num_azimuthal=48,
                radial_sampling="gauss-legendre",
            ),
            1e-5,
        ),
        (
            DiskDetector(
                radius=25.0,
                num_radial=48,
                num_azimuthal=48,
                radial_sampling="equal-area",
            ),
            1e-4,
        ),
    ],
)
def test_detector_geometry_contract_and_oam(
    detector: DetectorGeometry, tol: float
) -> None:
    grid = detector.build_grid(distance=400.0, reflection_angle=0.25, direction=-1)
    assert grid.is_polar == detector.is_polar
    assert grid.grid_shape == detector.grid_shape
    assert grid.lab_positions_flat.shape == (detector.num_pixels, 3)

    omega = 20.0
    x = grid.local_coords_2d[..., 0]
    y = grid.local_coords_2d[..., 1]
    r_det = np.linalg.norm(grid.local_coords_2d, axis=-1)
    field = _lg_field_on_grid(x, y, r_det, omega, p=1, l=-2)

    dL_z = detector.compute_oam_spectral_density(grid, field, omega)
    oam_lab = compute_oam_per_photon(
        grid.local_coords_2d,
        field,
        dL_z,
        omega,
        propagation_sign=1,
        area_weights=grid.area_weights_2d,
    )
    assert oam_lab == pytest.approx(-2.0, abs=tol)


def test_radial_line_and_fixed_placement() -> None:
    line = RadialLineDetector(
        max_radius=20.0, num_angles=17, azimuth_rad=0.5
    ).build_line(distance=100.0, reflection_angle=0.1, direction=-1)
    assert line.radii.shape == (17,)
    assert line.lab_positions.shape == (17, 3)

    det = DiskDetector(radius=10.0, num_radial=8, num_azimuthal=16)
    placement = FixedPlacement(geometry=det, distance=250.0)
    from electrodynamics.optics import (
        ConstantEnvelope,
        LaserPulse,
        PlaneWave,
        Polarizations,
    )

    pulse = LaserPulse(
        beam=PlaneWave.from_a0(0.057, 0.1, Polarizations.LINEAR_X.value),
        envelope=ConstantEnvelope(),
    )
    resolved = placement.resolve(pulse=pulse, gamma=2.0, reflection_angle=0.2)
    assert resolved.reflection_angle == pytest.approx(0.2)
    assert resolved.distance == pytest.approx(250.0)
