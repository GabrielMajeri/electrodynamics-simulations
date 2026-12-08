import math

import jax.numpy as jnp
import numpy as np
import pytest

from electrodynamics.constants import DEFAULT_LASER_FREQUENCY
from electrodynamics.constants import ELECTRON_MASS as m_e
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.dynamics import LabTimeRK4, ProperTimeRK4, Stepper, rk4_step_jit
from electrodynamics.optics import (
    CosineSquaredPulse,
    LaguerreGaussBeam,
    LaserPulse,
    Polarizations,
)


@pytest.mark.parametrize("stepper", [LabTimeRK4(), ProperTimeRK4()])
def test_stepper_mass_shell_conservation(jax_config, stepper: Stepper) -> None:
    freq = DEFAULT_LASER_FREQUENCY
    wl = (2.0 * math.pi * c) / freq
    pulse = LaserPulse(
        beam=LaguerreGaussBeam.from_a0(
            freq, 1.0, Polarizations.RIGHT_CIRCULAR.value, 3.0 * wl, 0, 1
        ),
        envelope=CosineSquaredPulse(phi_0=0.0, tau_0=100.0),
    )

    pos = jnp.array([[0.0, 100.0, 100.0, 0.0]])
    mom = jnp.array([[m_e * c, 0.0, 0.0, 0.0]])
    dt = 0.5
    for _ in range(40):
        pos, mom = rk4_step_jit(pos, mom, dt, stepper, pulse)

    norm_sq = mom[0, 0] ** 2 - jnp.sum(mom[0, 1:] ** 2)
    np.testing.assert_allclose(norm_sq, (m_e * c) ** 2, rtol=1e-8)
