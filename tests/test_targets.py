import math

import numpy as np
import pytest

from electrodynamics.constants import ELECTRON_MASS as m_e
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.targets import (
    AtRest,
    BallGeometry,
    DiskGeometry,
    MomentumDistribution,
    MonoenergeticBeam,
    NanofiberGeometry,
    SingleElectronGeometry,
    Target,
    TargetGeometry,
    ThinSheetGeometry,
)


@pytest.mark.parametrize(
    "geometry",
    [
        SingleElectronGeometry(position=(1.0, -2.0, 3.0)),
        DiskGeometry(radius=25.0, num_particles=64, z_center=-5.0),
        ThinSheetGeometry(radius=20.0, num_particles=64, sampling="polar-grid"),
        ThinSheetGeometry(radius=20.0, num_particles=64, sampling="fibonacci"),
        ThinSheetGeometry(
            radius=20.0, num_particles=64, thickness=2.0, sampling="random"
        ),
        BallGeometry(radius=15.0, num_particles=64),
        NanofiberGeometry(
            radius=5.0, length=40.0, num_particles=64, skin_depth=1.0, z_start=2.0
        ),
    ],
)
@pytest.mark.parametrize(
    "momentum",
    [
        AtRest(),
        MonoenergeticBeam(gamma=3.5, direction=(0.0, 0.0, -1.0)),
        MonoenergeticBeam.from_beta(0.5, direction=(1.0, 0.0, -1.0)),
    ],
)
def test_target_composition_and_mass_shell(
    geometry: TargetGeometry, momentum: MomentumDistribution
) -> None:
    target = Target(geometry=geometry, momentum=momentum, initial_ct=12.0)
    bunch = target.sample(np.random.default_rng(123))

    n = geometry.num_particles
    assert bunch.positions.shape == (n, 4)
    assert bunch.momenta.shape == (n, 4)
    np.testing.assert_allclose(bunch.positions[:, 0], 12.0)

    # Relativistic 4-momentum mass-shell invariant: u_0^2 - |u|^2 == (m * c)^2
    norm_sq = bunch.momenta[:, 0] ** 2 - np.sum(bunch.momenta[:, 1:] ** 2, axis=-1)
    np.testing.assert_allclose(norm_sq, (m_e * c) ** 2, rtol=1e-12)
    assert bunch.metadata["nominal_gamma"] == pytest.approx(momentum.nominal_gamma)

    if isinstance(geometry, SingleElectronGeometry):
        np.testing.assert_allclose(bunch.positions[0, 1:], [1.0, -2.0, 3.0])
    elif isinstance(geometry, BallGeometry):
        assert np.all(
            np.linalg.norm(bunch.positions[:, 1:], axis=-1) <= geometry.radius + 1e-12
        )
    elif isinstance(geometry, NanofiberGeometry):
        r = np.hypot(bunch.positions[:, 1], bunch.positions[:, 2])
        assert np.all(r >= geometry.radius - geometry.skin_depth - 1e-12)
        assert np.all(r <= geometry.radius + 1e-12)
        assert np.all((bunch.positions[:, 3] >= 2.0) & (bunch.positions[:, 3] <= 42.0))
    else:
        r = np.hypot(bunch.positions[:, 1], bunch.positions[:, 2])
        characteristic_radius = geometry.characteristic_radius()
        assert characteristic_radius is not None
        assert np.all(r <= characteristic_radius + 1e-12)
        assert math.isfinite(geometry.characteristic_thickness())
