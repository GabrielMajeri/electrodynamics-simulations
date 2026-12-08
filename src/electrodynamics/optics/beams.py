from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import cos, exp, factorial, pi, sin, sqrt
from typing import ClassVar, NamedTuple, Self

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np
from scipy.special import eval_genlaguerre

from electrodynamics.constants import (
    ELECTRON_CHARGE as q,
)
from electrodynamics.constants import (
    ELECTRON_MASS as m_e,
)
from electrodynamics.constants import (
    SPEED_OF_LIGHT as c,
)
from electrodynamics.optics.polarization import Polarization


class EMField(NamedTuple):
    """Convenience wrapper for the electric and magnetic field vectors.

    Magnetic field is scaled as ``B_beam = B_Gauss / c`` (Lorentz-force units).
    """

    electric_field: jax.Array
    magnetic_field: jax.Array


@jdc.jit
def laguerre_polynomial(
    n: jdc.Static[int], alpha: jdc.Static[float], x: float | jax.Array
) -> float | jax.Array:
    """Evaluates generalized Laguerre polynomial ``L_n^alpha(x)`` via stable recurrence."""
    if n == 0:
        return 1
    if n == 1:
        return 1 + alpha - x
    if n == 2:
        return 0.5 * (jnp.pow(x, 2) - 2 * (alpha + 2) * x + (alpha + 1) * (alpha + 2))
    return (
        (2 * n - 1 + alpha - x) * laguerre_polynomial(n - 1, alpha, x)
        - (n - 1 + alpha) * laguerre_polynomial(n - 2, alpha, x)
    ) / n


@jdc.jit
def laguerre_polynomial_derivative(
    n: jdc.Static[int], alpha: jdc.Static[float], x: float | jax.Array
) -> float | jax.Array:
    """Exact derivative ``d/dx L_n^alpha(x) = -L_{n-1}^{alpha+1}(x)``."""
    if n <= 0:
        return 0.0
    return -laguerre_polynomial(n - 1, alpha + 1, x)


def _oblique_disk_interception_fraction(
    beam: GaussianBeam | LaguerreGaussBeam,
    aperture_radius: float,
    z_plane: float,
    incidence_angle: float,
    num_radial: int,
    num_azimuthal: int,
) -> float:
    """Computes beam power fraction intercepted by a circular aperture at ``z = z_plane``
    under oblique incidence ``incidence_angle`` using polar Gauss-Legendre quadrature.
    """
    t_gl, w_gl = np.polynomial.legendre.leggauss(num_radial)
    radii_1d = 0.5 * aperture_radius * (t_gl + 1.0)
    radial_weights_1d = 0.5 * aperture_radius * radii_1d * w_gl
    angles_1d = (
        2.0 * np.pi * np.arange(num_azimuthal, dtype=np.float64)
    ) / num_azimuthal
    dphi = (2.0 * np.pi) / num_azimuthal

    r_grid, phi_grid = np.meshgrid(radii_1d, angles_1d, indexing="ij")
    x = (r_grid * np.cos(phi_grid)).reshape(-1)
    y = (r_grid * np.sin(phi_grid)).reshape(-1)
    area_weights = np.broadcast_to(
        radial_weights_1d[:, None] * dphi, (num_radial, num_azimuthal)
    ).reshape(-1)

    cos_t = cos(incidence_angle)
    sin_t = sin(incidence_angle)
    x_b = x * cos_t - z_plane * sin_t
    y_b = y
    z_b = np.full_like(x, z_plane * cos_t) + x * sin_t

    u_sq_norm = beam.transverse_intensity_normalized(x_b, y_b, z_b)
    total_transverse_norm = beam.transverse_power_integral()
    assert total_transverse_norm is not None
    frac = float(np.sum(cos_t * u_sq_norm * area_weights) / total_transverse_norm)
    return float(np.clip(frac, 0.0, 1.0))


@dataclass(frozen=True)
class BeamProfile(ABC):
    """Abstract base class for spatial laser beam profiles."""

    type_name: ClassVar[str] = "BeamProfile"

    frequency: float
    amplitude: float
    polarization: Polarization

    def __post_init__(self) -> None:
        if self.frequency <= 0.0:
            raise ValueError(f"frequency must be positive, got {self.frequency}")

    @property
    def wavelength(self) -> float:
        "Laser wavelength ``lambda_0 = 2 * pi * c / omega_0`` in atomic units."
        return (2.0 * pi * c) / self.frequency

    @property
    def period(self) -> float:
        "Optical period ``T_0 = 2 * pi / omega_0`` in atomic units."
        return (2.0 * pi) / self.frequency

    @property
    def wavenumber(self) -> float:
        "Vacuum wavenumber ``k_0 = omega_0 / c`` in atomic units."
        return self.frequency / c

    @property
    def a_0(self) -> float:
        "Dimensionless normalized vector potential ``a_0 = |q| E_0 / (m_e c omega_0)``."
        return (self.amplitude * abs(q)) / (m_e * c * self.frequency)

    @classmethod
    def _amplitude_from_a0(cls, frequency: float, a_0: float) -> float:
        return a_0 * m_e * c * frequency / abs(q)

    @abstractmethod
    def evaluate_fields(
        self, position: jax.Array, exact_paraxial: bool | None = None
    ) -> EMField:
        "Evaluates Lorentz-unit ``(E, B_beam)`` at 4-positions ``(ct, x, y, z)``."

    @abstractmethod
    def transverse_intensity_normalized(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray | float = 0.0
    ) -> np.ndarray:
        "Evaluates normalized transverse mode intensity ``|u(x, y, z)|^2 / E_0^2``."

    @abstractmethod
    def transverse_power_integral(self) -> float | None:
        "Returns ``iint |u(x, y)|^2 / E_0^2 dA`` or ``None`` for infinite plane waves."

    @abstractmethod
    def interception_fraction(
        self,
        aperture_radius: float,
        z_plane: float = 0.0,
        incidence_angle: float = 0.0,
        num_radial: int = 48,
        num_azimuthal: int = 32,
    ) -> float:
        "Fraction of incident beam power passing through a circular aperture on ``z = z_plane``."

    @abstractmethod
    def mode_order(self) -> int:
        "Effective beam quality order ``2*p + |l| + 1`` (``1`` for Gaussian / plane wave)."


@dataclass(frozen=True)
class PlaneWave(BeamProfile):
    """Monochromatic plane wave propagating along ``+z``."""

    type_name: ClassVar[str] = "PlaneWave"

    @classmethod
    def from_a0(cls, frequency: float, a_0: float, polarization: Polarization) -> Self:
        return cls(
            frequency=frequency,
            amplitude=cls._amplitude_from_a0(frequency, a_0),
            polarization=polarization,
        )

    def evaluate_fields(
        self, position: jax.Array, exact_paraxial: bool | None = None
    ) -> EMField:
        _ = exact_paraxial
        return _eval_plane_wave_fields(self, position)

    def transverse_intensity_normalized(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray | float = 0.0
    ) -> np.ndarray:
        _ = y, z
        return np.ones_like(np.asarray(x, dtype=np.float64), dtype=np.float64)

    def transverse_power_integral(self) -> float | None:
        return None

    def interception_fraction(
        self,
        aperture_radius: float,
        z_plane: float = 0.0,
        incidence_angle: float = 0.0,
        num_radial: int = 48,
        num_azimuthal: int = 32,
    ) -> float:
        raise ValueError(
            "PlaneWave has infinite transverse power; interception_fraction is undefined."
        )

    def mode_order(self) -> int:
        return 1


@dataclass(frozen=True)
class GaussianBeam(BeamProfile):
    """Fundamental paraxial Gaussian beam with ``iint |u|^2 dA = (pi/2) w_0^2 E_0^2``."""

    type_name: ClassVar[str] = "GaussianBeam"

    waist_radius: float
    exact_paraxial: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.waist_radius <= 0.0:
            raise ValueError(f"waist_radius must be positive, got {self.waist_radius}")

    @classmethod
    def from_a0(
        cls,
        frequency: float,
        a_0: float,
        polarization: Polarization,
        waist_radius: float,
        *,
        exact_paraxial: bool = True,
    ) -> Self:
        return cls(
            frequency=frequency,
            amplitude=cls._amplitude_from_a0(frequency, a_0),
            polarization=polarization,
            waist_radius=waist_radius,
            exact_paraxial=exact_paraxial,
        )

    @property
    def rayleigh_range(self) -> float:
        "Vacuum Rayleigh range ``z_R = pi * w_0^2 / lambda_0``."
        return (pi * self.waist_radius**2) / self.wavelength

    def evaluate_fields(
        self, position: jax.Array, exact_paraxial: bool | None = None
    ) -> EMField:
        use_exact = self.exact_paraxial if exact_paraxial is None else exact_paraxial
        return _eval_gaussian_beam_fields(self, position, use_exact)

    def transverse_intensity_normalized(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray | float = 0.0
    ) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        z_arr = np.broadcast_to(np.asarray(z, dtype=np.float64), x_arr.shape)
        w_0 = self.waist_radius
        w_z = w_0 * np.sqrt(1.0 + (z_arr / self.rayleigh_range) ** 2)
        r_sq = x_arr**2 + y_arr**2
        return ((w_0 / w_z) ** 2) * np.exp(-2.0 * r_sq / (w_z**2))

    def transverse_power_integral(self) -> float:
        return 0.5 * pi * (self.waist_radius**2)

    def interception_fraction(
        self,
        aperture_radius: float,
        z_plane: float = 0.0,
        incidence_angle: float = 0.0,
        num_radial: int = 48,
        num_azimuthal: int = 32,
    ) -> float:
        if aperture_radius < 0.0:
            raise ValueError(
                f"``aperture_radius`` must be non-negative, got {aperture_radius}"
            )

        if aperture_radius == 0.0:
            return 0.0

        if abs(incidence_angle) < 1e-12:
            w_z = self.waist_radius * sqrt(1.0 + (z_plane / self.rayleigh_range) ** 2)
            xi_max = 2.0 * (aperture_radius / w_z) ** 2
            return float(np.clip(1.0 - exp(-xi_max), 0.0, 1.0))

        return _oblique_disk_interception_fraction(
            self, aperture_radius, z_plane, incidence_angle, num_radial, num_azimuthal
        )

    def mode_order(self) -> int:
        return 1


@dataclass(frozen=True)
class LaguerreGaussBeam(BeamProfile):
    """Paraxial Laguerre-Gauss beam ``LG_{p, l}`` with Hu et al. (2018) normalization
    ``sqrt(2 * p! / (p + |l|)!)``, giving ``iint |u|^2 dA = pi w_0^2 E_0^2``.
    """

    type_name: ClassVar[str] = "LaguerreGaussBeam"

    waist_radius: float
    radial_index: int = 0
    azimuthal_index: int = 0
    exact_paraxial: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.waist_radius <= 0.0:
            raise ValueError(f"waist_radius must be positive, got {self.waist_radius}")
        if self.radial_index < 0:
            raise ValueError(f"radial_index must be >= 0, got {self.radial_index}")

    @classmethod
    def from_a0(
        cls,
        frequency: float,
        a_0: float,
        polarization: Polarization,
        waist_radius: float,
        radial_index: int = 0,
        azimuthal_index: int = 0,
        *,
        exact_paraxial: bool = True,
    ) -> Self:
        return cls(
            frequency=frequency,
            amplitude=cls._amplitude_from_a0(frequency, a_0),
            polarization=polarization,
            waist_radius=waist_radius,
            radial_index=radial_index,
            azimuthal_index=azimuthal_index,
            exact_paraxial=exact_paraxial,
        )

    @property
    def rayleigh_range(self) -> float:
        "Vacuum Rayleigh range ``z_R = pi * w_0^2 / lambda_0``."
        return (pi * self.waist_radius**2) / self.wavelength

    def evaluate_fields(
        self, position: jax.Array, exact_paraxial: bool | None = None
    ) -> EMField:
        use_exact = self.exact_paraxial if exact_paraxial is None else exact_paraxial
        return _eval_laguerre_gauss_beam_fields(self, position, use_exact)

    def transverse_intensity_normalized(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray | float = 0.0
    ) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        z_arr = np.broadcast_to(np.asarray(z, dtype=np.float64), x_arr.shape)
        w_0 = self.waist_radius
        w_z = w_0 * np.sqrt(1.0 + (z_arr / self.rayleigh_range) ** 2)
        r_sq = x_arr**2 + y_arr**2
        p = self.radial_index
        abs_l = abs(self.azimuthal_index)
        norm_sq = 2.0 * factorial(p) / factorial(p + abs_l)
        xi = 2.0 * r_sq / (w_z**2)
        L_val = eval_genlaguerre(p, abs_l, xi)
        return norm_sq * ((w_0 / w_z) ** 2) * (xi**abs_l) * np.exp(-xi) * (L_val**2)

    def transverse_power_integral(self) -> float:
        return pi * (self.waist_radius**2)

    def interception_fraction(
        self,
        aperture_radius: float,
        z_plane: float = 0.0,
        incidence_angle: float = 0.0,
        num_radial: int = 48,
        num_azimuthal: int = 32,
    ) -> float:
        if aperture_radius < 0.0:
            raise ValueError(
                f"aperture_radius must be non-negative, got {aperture_radius}"
            )
        if aperture_radius == 0.0:
            return 0.0
        if abs(incidence_angle) < 1e-12:
            w_z = self.waist_radius * sqrt(1.0 + (z_plane / self.rayleigh_range) ** 2)
            xi_max = 2.0 * (aperture_radius / w_z) ** 2
            p = self.radial_index
            abs_l = abs(self.azimuthal_index)
            xi_upper = min(xi_max, 80.0 + 4.0 * p + 2.0 * abs_l)
            n_nodes = max(num_radial, 2 * p + abs_l + 32)
            t_gl, w_gl = np.polynomial.legendre.leggauss(n_nodes)
            xi = 0.5 * xi_upper * (t_gl + 1.0)
            w_xi = 0.5 * xi_upper * w_gl
            L_val = eval_genlaguerre(p, abs_l, xi)
            integrand = (xi**abs_l) * np.exp(-xi) * (L_val**2)
            frac = (factorial(p) / factorial(p + abs_l)) * float(
                np.sum(integrand * w_xi)
            )
            return float(np.clip(frac, 0.0, 1.0))
        return _oblique_disk_interception_fraction(
            self, aperture_radius, z_plane, incidence_angle, num_radial, num_azimuthal
        )

    def mode_order(self) -> int:
        return 2 * self.radial_index + abs(self.azimuthal_index) + 1


@jdc.jit
def _eval_plane_wave_fields(
    beam: jdc.Static[PlaneWave], position: jax.Array
) -> EMField:
    assert position.shape[-1] == 4, "Positions must be 4-vectors"
    tc, _, _, z = position.T
    t = tc / c

    phasor = beam.amplitude * jnp.exp(1j * (beam.frequency * t - beam.wavenumber * z))
    E_x = jnp.real(beam.polarization.x * phasor)
    E_y = jnp.real(beam.polarization.y * phasor)
    E_z = jnp.zeros_like(E_x)

    E = jnp.vstack((E_x, E_y, E_z)).T
    B = jnp.vstack((-E_y / c, E_x / c, jnp.zeros_like(E_x))).T
    return EMField(electric_field=E, magnetic_field=B)


@jdc.jit
def _eval_gaussian_beam_fields(
    beam: jdc.Static[GaussianBeam],
    position: jax.Array,
    use_exact: jdc.Static[bool],
) -> EMField:
    assert position.shape[-1] == 4, "Positions must be 4-vectors"
    tc, x, y, z = position.T
    t = tc / c

    r = jnp.hypot(x, y)
    rayleigh_range = beam.rayleigh_range
    w_z = beam.waist_radius * jnp.sqrt(1 + (z / rayleigh_range) ** 2)
    wave_number = beam.wavenumber

    zero_z = jnp.isclose(z, 0)
    curvature_radius = jnp.where(
        zero_z, jnp.inf, z * (1 + jnp.square(rayleigh_range / jnp.where(zero_z, 1, z)))
    )
    gouy_phase = jnp.arctan(z / rayleigh_range)

    coefficients = (
        beam.amplitude
        * (beam.waist_radius / w_z)
        * jnp.exp(-(r**2) / (w_z**2))
        * jnp.exp(
            -1j
            * (
                wave_number * z
                + wave_number * (r**2) / (2 * curvature_radius)
                - gouy_phase
            )
            + 1j * beam.frequency * t
        )
    )

    E_x = beam.polarization.x * coefficients
    E_y = beam.polarization.y * coefficients
    B_x = -E_y / c
    B_y = E_x / c

    if not use_exact:
        E_z = (2j) / (wave_number * w_z**2) * (x * E_x + y * E_y)
        B_z = (2j) / (beam.frequency * w_z**2) * (y * E_x - x * E_y)
    else:
        safe_R = jnp.where(zero_z, jnp.inf, curvature_radius)
        Q = 2.0 / w_z**2 + jnp.where(zero_z, 0.0, 1j * wave_number / safe_R)
        E_z = (1j * Q / wave_number) * (x * E_x + y * E_y)
        B_z = (1j * Q / beam.frequency) * (y * E_x - x * E_y)

    E = jnp.vstack((jnp.real(E_x), jnp.real(E_y), jnp.real(E_z))).T
    B = jnp.vstack((jnp.real(B_x), jnp.real(B_y), jnp.real(B_z))).T
    return EMField(electric_field=E, magnetic_field=B)


@jdc.jit
def _eval_laguerre_gauss_beam_fields(
    beam: jdc.Static[LaguerreGaussBeam],
    position: jax.Array,
    use_exact: jdc.Static[bool],
) -> EMField:
    assert position.shape[-1] == 4, "Positions must be 4-vectors"
    tc, x, y, z = position.T
    t = tc / c

    r = jnp.hypot(x, y)
    p = beam.radial_index
    l = beam.azimuthal_index
    abs_l = abs(l)

    normalization_factor = sqrt(2 * factorial(p) / factorial(p + abs_l))
    rayleigh_length = beam.rayleigh_range
    w_z = beam.waist_radius * jnp.sqrt(1 + (z / rayleigh_length) ** 2)
    wave_number = beam.wavenumber

    small_z = jnp.abs(z) < 1e-8
    safe_z = jnp.where(small_z, 1.0, z)
    curvature_radius = jnp.where(
        small_z, jnp.inf, z * (1 + jnp.square(rayleigh_length / safe_z))
    )
    safe_curvature_radius = jnp.where(small_z, 1.0, curvature_radius)
    curvature_term = jnp.where(small_z, 0.0, (r**2) / (2 * safe_curvature_radius))
    gouy_phase = jnp.arctan(z / rayleigh_length)

    r_over_wz_sq = (r / w_z) ** 2
    xi = 2 * r_over_wz_sq
    L_val = laguerre_polynomial(p, abs_l, xi)

    phi_env = (
        normalization_factor
        * beam.amplitude
        * (beam.waist_radius / w_z)
        * jnp.exp(-r_over_wz_sq)
        * jnp.exp(
            -1j
            * (
                wave_number * z
                + wave_number * curvature_term
                - (2 * p + abs_l + 1) * gouy_phase
            )
            + 1j * beam.frequency * t
        )
    )

    # Singularity-free Cartesian vortex factor: [(sqrt(2)/w_z) * (x - i * sgn(l) * y)]^|l|
    s = 1 if l >= 0 else -1
    v_base = (x - 1j * s * y) * (jnp.sqrt(2) / w_z)

    if abs_l == 0:
        V_val = 1.0 + 0j
        dV_dx = 0.0 + 0j
    elif abs_l == 1:
        V_val = v_base
        dV_dx = (jnp.sqrt(2) / w_z) + 0j
    else:
        V_val = v_base**abs_l
        dV_dx = abs_l * (jnp.sqrt(2) / w_z) * (v_base ** (abs_l - 1))
    dV_dy = -1j * s * dV_dx

    coefficients = phi_env * V_val * L_val
    E_x = beam.polarization.x * coefficients
    E_y = beam.polarization.y * coefficients
    B_x = -E_y / c
    B_y = E_x / c

    if not use_exact:
        E_z = (2j) / (wave_number * w_z**2) * (x * E_x + y * E_y)
        B_z = (2j) / (beam.frequency * w_z**2) * (y * E_x - x * E_y)
    else:
        dL_val = laguerre_polynomial_derivative(p, abs_l, xi)
        Q = 2.0 / w_z**2 + jnp.where(
            small_z, 0.0, 1j * wave_number / safe_curvature_radius
        )
        T_env = phi_env * (Q * V_val * L_val - V_val * (4.0 / w_z**2) * dL_val)
        du_dx = phi_env * dV_dx * L_val - x * T_env
        du_dy = phi_env * dV_dy * L_val - y * T_env

        E_z = (-1j / wave_number) * (
            beam.polarization.x * du_dx + beam.polarization.y * du_dy
        )
        B_z = (1j / beam.frequency) * (
            beam.polarization.y * du_dx - beam.polarization.x * du_dy
        )

    E = jnp.vstack((jnp.real(E_x), jnp.real(E_y), jnp.real(E_z))).T
    B = jnp.vstack((jnp.real(B_x), jnp.real(B_y), jnp.real(B_z))).T
    return EMField(electric_field=E, magnetic_field=B)
