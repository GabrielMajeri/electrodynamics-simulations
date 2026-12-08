"""Shared constructors and analytical field helpers for unit and benchmark tests."""

import math

import numpy as np
from scipy.special import eval_genlaguerre

from electrodynamics.constants import DEFAULT_LASER_FREQUENCY, SPEED_OF_LIGHT
from electrodynamics.optics import (
    GaussianBeam,
    LaguerreGaussBeam,
    PlaneWave,
    Polarization,
    Polarizations,
)


def make_lg_beam(
    p: int = 0,
    l: int = 1,
    *,
    a_0: float = 0.1,
    waist_lambda: float = 5.0,
    omega: float = DEFAULT_LASER_FREQUENCY,
    polarization: Polarization = Polarizations.LINEAR_X.value,
    exact_paraxial: bool = True,
) -> LaguerreGaussBeam:
    wavelength = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    return LaguerreGaussBeam.from_a0(
        frequency=omega,
        a_0=a_0,
        polarization=polarization,
        waist_radius=waist_lambda * wavelength,
        radial_index=p,
        azimuthal_index=l,
        exact_paraxial=exact_paraxial,
    )


def make_gaussian_beam(
    *,
    a_0: float = 0.1,
    waist_lambda: float = 5.0,
    omega: float = DEFAULT_LASER_FREQUENCY,
    polarization: Polarization = Polarizations.LINEAR_X.value,
    exact_paraxial: bool = True,
) -> GaussianBeam:
    wavelength = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    return GaussianBeam.from_a0(
        frequency=omega,
        a_0=a_0,
        polarization=polarization,
        waist_radius=waist_lambda * wavelength,
        exact_paraxial=exact_paraxial,
    )


def make_plane_wave(
    *,
    a_0: float = 0.1,
    omega: float = DEFAULT_LASER_FREQUENCY,
    polarization: Polarization = Polarizations.LINEAR_X.value,
) -> PlaneWave:
    return PlaneWave.from_a0(frequency=omega, a_0=a_0, polarization=polarization)


def eval_orthonormal_lg_mode(
    x: np.ndarray,
    y: np.ndarray,
    waist: float,
    p: int,
    l: int,
) -> np.ndarray:
    """Analytical unit-L2-norm Laguerre-Gauss mode on a transverse ``(x, y)`` plane."""
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    abs_l = abs(l)
    norm = (
        math.sqrt(2.0 * math.factorial(p) / (math.pi * math.factorial(p + abs_l)))
        / waist
    )
    xi = 2.0 * (r / waist) ** 2
    return (
        norm
        * ((math.sqrt(2.0) * r / waist) ** abs_l)
        * eval_genlaguerre(p, abs_l, xi)
        * np.exp(-(r**2) / (waist**2))
        * np.exp(1j * l * phi)
    )
