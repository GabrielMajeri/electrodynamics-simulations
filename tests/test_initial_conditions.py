import numpy as np

from electrodynamics.constants import (
    ELECTRON_MASS as m_e,
)
from electrodynamics.constants import (
    SPEED_OF_LIGHT as c,
)
from electrodynamics.initial_conditions import (
    generate_initial_particle_momenta_at_rest,
    generate_initial_particle_momenta_moving_towards_laser,
    generate_initial_positions_in_nanofiber,
    generate_initial_positions_in_nanofiber_surface,
    generate_initial_positions_on_thin_sheet,
    generate_initial_positions_uniformly_on_disk,
    generate_initial_positions_uniformly_within_ball,
    generate_nanofiber_initial_positions,
    to_position_four_vectors,
)


def test_initial_conditions_disk():
    rng = np.random.default_rng(123)
    radius = 50.0
    n = 2000
    pos = generate_initial_positions_uniformly_on_disk(rng, radius, n)

    assert pos.shape == (n, 3)
    # Check z coordinates are zero
    np.testing.assert_allclose(pos[:, 2], 0.0)
    # Check all points lie within disk
    radii = np.hypot(pos[:, 0], pos[:, 1])
    assert np.all(radii <= radius)
    # Mean should be close to zero
    assert abs(pos[:, 0].mean()) < 5.0
    assert abs(pos[:, 1].mean()) < 5.0


def test_initial_conditions_ball():
    rng = np.random.default_rng(123)
    radius = 30.0
    n = 1500
    pos = generate_initial_positions_uniformly_within_ball(rng, radius, n)

    assert pos.shape == (n, 3)
    radii = np.linalg.norm(pos, axis=-1)
    assert np.all(radii <= radius + 1e-12)


def test_initial_momenta_energy_momentum_relation():
    gamma = 2.5
    n = 100
    momenta = generate_initial_particle_momenta_moving_towards_laser(n, gamma, m_e)

    assert momenta.shape == (n, 4)
    # u^0 = gamma * m * c
    np.testing.assert_allclose(momenta[:, 0], gamma * m_e * c)
    # u^3 = -sqrt(gamma^2 - 1) * m * c
    np.testing.assert_allclose(momenta[:, 3], -np.sqrt(gamma**2 - 1) * m_e * c)
    # 4-momentum norm: u_0^2 - |u|^2 = (m * c)^2
    norm_sq = momenta[:, 0] ** 2 - np.sum(momenta[:, 1:] ** 2, axis=-1)
    np.testing.assert_allclose(norm_sq, (m_e * c) ** 2, rtol=1e-10)


def test_initial_conditions_nanofiber():
    rng = np.random.default_rng(42)
    radius = 10.0
    length = 100.0
    n = 2000
    pos = generate_initial_positions_in_nanofiber(rng, radius, length, n, z_start=15.0)

    assert pos.shape == (n, 3)
    # Check transverse radial bounds
    radii = np.hypot(pos[:, 0], pos[:, 1])
    assert np.all(radii <= radius)
    # Check longitudinal bounds
    assert np.all(pos[:, 2] >= 15.0)
    assert np.all(pos[:, 2] <= 115.0)
    # Check average is near center
    assert abs(pos[:, 0].mean()) < 1.0
    assert abs(pos[:, 1].mean()) < 1.0
    assert abs(pos[:, 2].mean() - 65.0) < 5.0


def test_initial_conditions_nanofiber_surface():
    rng = np.random.default_rng(42)
    radius = 10.0
    skin = 2.0
    length = 50.0
    n = 1500
    pos = generate_initial_positions_in_nanofiber_surface(
        rng, radius, skin, length, n, z_start=0.0
    )

    assert pos.shape == (n, 3)
    radii = np.hypot(pos[:, 0], pos[:, 1])
    assert np.all(radii >= radius - skin - 1e-12)
    assert np.all(radii <= radius + 1e-12)


def test_initial_momenta_at_rest():
    n = 50
    momenta = generate_initial_particle_momenta_at_rest(n, m_e)
    assert momenta.shape == (n, 4)
    np.testing.assert_allclose(momenta[:, 0], m_e * c)
    np.testing.assert_allclose(momenta[:, 1:], 0.0)
    norm_sq = momenta[:, 0] ** 2 - np.sum(momenta[:, 1:] ** 2, axis=-1)
    np.testing.assert_allclose(norm_sq, (m_e * c) ** 2, rtol=1e-10)


def test_initial_conditions_thin_sheet_polar_grid() -> None:
    radius = 25.0
    n = 1024
    positions = generate_initial_positions_on_thin_sheet(
        disk_radius=radius,
        num_particles=n,
        z_center=12.5,
        thickness=0.0,
        sampling_method="polar-grid",
    )
    assert positions.shape == (n, 3)
    np.testing.assert_allclose(positions[:, 2], 12.5)
    radii = np.hypot(positions[:, 0], positions[:, 1])
    assert np.all(radii <= radius)
    # Azimuthal symmetry of polar-grid ensures exact cancellation of dipole moment
    np.testing.assert_allclose(positions[:, 0].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(positions[:, 1].mean(), 0.0, atol=1e-12)


def test_nanofiber_wrapper_and_four_vectors() -> None:
    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(7)

    pos_vol = generate_nanofiber_initial_positions(
        rng_a, 10.0, 50.0, 100, skin_depth=0.0
    )
    pos_ref = generate_initial_positions_in_nanofiber(rng_b, 10.0, 50.0, 100)
    np.testing.assert_allclose(pos_vol, pos_ref)

    pos_4d = to_position_four_vectors(pos_vol, ct=12.5)
    assert pos_4d.shape == (100, 4)
    np.testing.assert_allclose(pos_4d[:, 0], 12.5)
    np.testing.assert_allclose(pos_4d[:, 1:], pos_vol)
