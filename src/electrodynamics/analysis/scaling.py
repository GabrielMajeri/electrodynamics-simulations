from dataclasses import dataclass
from math import atan, cos, exp, factorial, inf, isclose, pi, radians, sin, sqrt, tan
from typing import Any, Literal

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks
from scipy.special import eval_genlaguerre, gammainc, gammaincinv, jv

from electrodynamics.analysis.energy import (
    compute_pulse_energy_integral,
    compute_spectral_energy_flux,
)
from electrodynamics.constants import (
    ELECTRON_CHARGE,
    ELECTRON_MASS,
    HARTREE_TO_EV,
    SPEED_OF_LIGHT,
    au_length_to_meters,
)
from electrodynamics.detectors.geometries import (
    DiskDetector,
    RadialLineDetector,
)
from electrodynamics.detectors.grid import DetectorGrid, RadialLineGrid
from electrodynamics.dynamics.radiation import (
    compute_doppler_shift_factor,
    compute_relativistic_reflection_parameters,
)
from electrodynamics.optics.beams import BeamProfile, GaussianBeam, LaguerreGaussBeam
from electrodynamics.optics.pulses import CosineSquaredPulse, PulseEnvelope

c = SPEED_OF_LIGHT
m_e = ELECTRON_MASS
q = ELECTRON_CHARGE

DEFAULT_CONTAINMENT_FRACTIONS: tuple[float, ...] = (0.5, 0.865, 0.9, 0.95, 0.99)


def _resolve_beam(beam: Any) -> GaussianBeam | LaguerreGaussBeam:
    if not isinstance(beam, (GaussianBeam, LaguerreGaussBeam)):
        raise TypeError(
            f"Expected GaussianBeam or LaguerreGaussBeam, got {type(beam).__name__}"
        )
    return beam


def _resolve_envelope(pulse: Any) -> PulseEnvelope:
    if not isinstance(pulse, PulseEnvelope):
        raise TypeError(f"Expected PulseEnvelope, got {type(pulse).__name__}")
    return pulse


def _format_containment_key(fraction: float) -> str:
    pct = round(fraction * 100.0, 3)
    if isclose(pct, round(pct), abs_tol=1e-9):
        return f"{round(pct)}"
    return f"{pct:g}".replace(".", "")


def compute_lg_radial_envelope(
    radii: np.ndarray | float,
    waist_radius: float,
    p: int = 0,
    l: int = 0,
    *,
    is_lg: bool = True,
) -> np.ndarray:
    """Evaluates dimensionless radial spatial amplitude ``u(r) / E_0`` at ``z = 0``.

    Preserves the intentional normalization difference:
    - ``is_lg=True`` (``LaguerreGaussBeam``): includes ``sqrt(2 * p! / (p + |l|)!)``.
    - ``is_lg=False`` (``GaussianBeam``): omits ``sqrt(2)`` (returns ``exp(-r^2 / w_0^2)``).
    """
    if waist_radius <= 0.0:
        raise ValueError(f"waist_radius must be positive, got {waist_radius}")
    if p < 0:
        raise ValueError(f"radial index p must be >= 0, got {p}")

    r_arr = np.asarray(radii, dtype=np.float64)
    if not is_lg:
        return np.exp(-np.square(r_arr / waist_radius))

    abs_l = abs(l)
    xi = 2.0 * np.square(r_arr / waist_radius)
    norm = sqrt(2.0 * factorial(p) / factorial(p + abs_l))
    vortex = np.power(xi, 0.5 * abs_l) if abs_l > 0 else np.ones_like(xi)
    laguerre = eval_genlaguerre(p, abs_l, xi)
    return norm * vortex * np.exp(-0.5 * xi) * laguerre


def compute_effective_a_rms(
    a_0: float,
    p: int = 0,
    l: int = 0,
    *,
    is_lg: bool = True,
    mode: Literal["peak", "intensity-weighted"] = "peak",
) -> float:
    """Computes cycle-averaged RMS dimensionless vector potential ``a_rms``."""
    if p < 0:
        raise ValueError(f"radial index p must be >= 0, got {p}")
    a_0_abs = abs(float(a_0))
    if a_0_abs == 0.0:
        return 0.0

    if mode == "peak":
        if not is_lg:
            return a_0_abs / sqrt(2.0)

        abs_l = abs(l)
        if p == 0:
            if abs_l == 0:
                return a_0_abs
            peak_sq = (abs_l**abs_l) * exp(-abs_l) / factorial(abs_l)
            return a_0_abs * sqrt(peak_sq)

        norm_sq = 2.0 * factorial(p) / factorial(p + abs_l)

        def neg_intensity(xi_val: float) -> float:
            if xi_val < 0.0:
                return 0.0
            v = (xi_val**abs_l) if abs_l > 0 else 1.0
            lag = float(eval_genlaguerre(p, abs_l, xi_val))
            return -(norm_sq * v * exp(-xi_val) * (lag**2))

        xi_max = 4.0 * (2 * p + abs_l + 2)
        grid = np.linspace(0.0, xi_max, 512)
        vals = np.array([neg_intensity(float(g)) for g in grid])
        idx = int(np.argmin(vals))
        lo = float(grid[max(0, idx - 2)])
        hi = float(grid[min(len(grid) - 1, idx + 2)])
        res = minimize_scalar(neg_intensity, bounds=(lo, hi), method="bounded")
        peak_u_sq = max(-float(res.fun), -float(vals[idx]))
        return a_0_abs * sqrt(0.5 * peak_u_sq)

    if mode == "intensity-weighted":
        if not is_lg:
            return 0.5 * a_0_abs

        abs_l = abs(l)
        xi_upper = 80.0 + 4.0 * p + 2.0 * abs_l
        n_nodes = max(64, 4 * p + 2 * abs_l + 48)
        t_gl, w_gl = np.polynomial.legendre.leggauss(n_nodes)
        xi = 0.5 * xi_upper * (t_gl + 1.0)
        w_xi = 0.5 * xi_upper * w_gl

        norm_sq = 2.0 * factorial(p) / factorial(p + abs_l)
        vortex = np.power(xi, abs_l) if abs_l > 0 else np.ones_like(xi)
        u_sq = (
            norm_sq * vortex * np.exp(-xi) * np.square(eval_genlaguerre(p, abs_l, xi))
        )
        num = float(np.sum(0.5 * np.square(u_sq) * w_xi))
        den = float(np.sum(u_sq * w_xi))
        return a_0_abs * sqrt(num / den)

    raise ValueError(
        f"Unknown a_rms mode '{mode}'. Expected 'peak' or 'intensity-weighted'."
    )


def compute_lg_encircled_energy_cdf(
    xi: float | np.ndarray,
    p: int = 0,
    l: int = 0,
) -> float | np.ndarray:
    """Evaluates exact normalized radial power CDF of an ``LG_{p, l}`` mode."""
    if p < 0:
        raise ValueError(f"radial index p must be >= 0, got {p}")

    scalar_input = np.ndim(xi) == 0
    xi_arr = np.asarray(xi, dtype=np.float64)
    abs_l = abs(l)

    if p == 0:
        cdf = gammainc(abs_l + 1, np.maximum(xi_arr, 0.0))
        cdf = np.clip(cdf, 0.0, 1.0)
        return float(cdf) if scalar_input else cdf

    prefactor = factorial(p) / factorial(p + abs_l)
    n_nodes = max(64, 4 * p + 2 * abs_l + 48)
    t_gl, w_gl = np.polynomial.legendre.leggauss(n_nodes)
    xi_cap = 100.0 + 4.0 * p + 2.0 * abs_l

    xi_flat = xi_arr.reshape(-1)
    out = np.zeros_like(xi_flat, dtype=np.float64)
    pos_mask = xi_flat > 0.0
    if np.any(pos_mask):
        upper = np.minimum(xi_flat[pos_mask], xi_cap)
        nodes = 0.5 * upper[:, None] * (t_gl[None, :] + 1.0)
        weights = 0.5 * upper[:, None] * w_gl[None, :]
        vortex = np.power(nodes, abs_l) if abs_l > 0 else np.ones_like(nodes)
        lag = eval_genlaguerre(p, abs_l, nodes)
        integrand = vortex * np.exp(-nodes) * np.square(lag)
        out[pos_mask] = np.clip(
            prefactor * np.sum(integrand * weights, axis=1), 0.0, 1.0
        )

    out_reshaped = out.reshape(xi_arr.shape)
    return float(out_reshaped) if scalar_input else out_reshaped


def compute_lg_encircled_energy_xi(
    containment_fraction: float,
    p: int = 0,
    l: int = 0,
) -> float:
    """Solves ``F_{p,l}(xi_eta) = eta`` for dimensionless radius squared ``xi_eta = 2*r^2/w^2``."""
    if not (0.0 < containment_fraction < 1.0):
        raise ValueError(
            f"containment_fraction must lie strictly in (0, 1), got {containment_fraction}"
        )
    if p < 0:
        raise ValueError(f"radial index p must be >= 0, got {p}")

    abs_l = abs(l)
    if p == 0:
        return float(gammaincinv(abs_l + 1, containment_fraction))

    xi_hi = max(2.0 * (2 * p + abs_l + 1), 4.0)
    while (
        float(compute_lg_encircled_energy_cdf(xi_hi, p=p, l=l)) <= containment_fraction
    ):
        xi_hi *= 2.0
        if xi_hi > 1e6:
            raise RuntimeError("Failed to bracket LG encircled-energy quantile")

    result = brentq(
        lambda x: (
            float(compute_lg_encircled_energy_cdf(x, p=p, l=l)) - containment_fraction
        ),
        0.0,
        xi_hi,
        xtol=1e-12,
        rtol=np.float64(1e-12),
    )
    assert isinstance(result, float)
    return result


def compute_longitudinal_form_factor(
    angles_rad: np.ndarray | float,
    wavelength_0: float,
    gamma: float,
    bunch_thickness: float,
    *,
    incidence_angle: float = 0.0,
    a_rms: float = 0.0,
) -> np.ndarray:
    """Computes coherent longitudinal bunch-thickness amplitude form factor ``F_z(theta)``."""
    if gamma < 1.0:
        raise ValueError(f"gamma must satisfy gamma >= 1, got {gamma}")
    if wavelength_0 <= 0.0:
        raise ValueError(f"wavelength_0 must be positive, got {wavelength_0}")
    if bunch_thickness < 0.0:
        raise ValueError(f"bunch_thickness must be >= 0, got {bunch_thickness}")

    angles = np.asarray(angles_rad, dtype=np.float64)
    if bunch_thickness == 0.0:
        return np.ones_like(angles, dtype=np.float64)

    _, theta_re, _, _ = compute_relativistic_reflection_parameters(
        gamma, incidence_angle
    )
    doppler = compute_doppler_shift_factor(
        gamma, m_e, q, a_rms, incidence_angle=incidence_angle
    )
    beta = sqrt(1.0 - 1.0 / (gamma**2))
    k_1 = (2.0 * pi * doppler) / wavelength_0
    q_z = (
        k_1
        * (cos(incidence_angle) + cos(theta_re) * np.cos(angles))
        / (1.0 + beta * cos(incidence_angle))
    )
    return np.sinc((q_z * bunch_thickness) / (2.0 * pi))


def compute_longitudinal_coherence_factor(
    angles_rad: np.ndarray | float,
    wavelength_0: float,
    gamma: float,
    bunch_thickness: float,
    num_electrons: int,
    *,
    incidence_angle: float = 0.0,
    a_rms: float = 0.0,
) -> np.ndarray:
    """Returns finite-thickness intensity multiplier relative to an ideal ``N_e^2`` thin sheet."""
    if num_electrons < 1:
        raise ValueError(f"num_electrons must be >= 1, got {num_electrons}")
    fz_sq = np.square(
        np.abs(
            compute_longitudinal_form_factor(
                angles_rad,
                wavelength_0,
                gamma,
                bunch_thickness,
                incidence_angle=incidence_angle,
                a_rms=a_rms,
            )
        )
    )
    return fz_sq + (1.0 - fz_sq) / float(num_electrons)


@dataclass(frozen=True)
class ParaxialScalingResult:
    "Analytical paraxial and kinematic scaling predictions for relativistic LG reflection."

    gamma: float
    beta: float
    incidence_angle: float
    theta_in_mirror_frame: float
    reflection_angle: float
    profile_tilt_angle: float
    a_0: float
    a_rms: float
    doppler_factor_linear: float
    doppler_factor: float
    wavelength_0: float
    omega_0: float
    wavelength_1: float
    omega_1: float
    photon_energy_ev: float
    waist_0: float
    waist_0_x: float
    waist_0_y: float
    p: int
    l: int
    is_lg: bool
    rayleigh_range_0: float
    rayleigh_range_1: float
    rayleigh_range_1_x: float
    rayleigh_range_1_y: float
    theta_0: float
    theta_d4sigma: float
    theta_d4sigma_x: float
    theta_d4sigma_y: float
    encircled_half_angles: dict[float, float]
    theta_rel: float
    crossover_waist: float
    is_coherent_narrowed: bool
    is_paraxial_valid: bool

    def beam_radius_at(self, distance: float) -> float:
        return self.waist_0 * sqrt(1.0 + (distance / self.rayleigh_range_1) ** 2)

    def beam_radii_xy_at(self, distance: float) -> tuple[float, float]:
        w_x = self.waist_0_x * sqrt(1.0 + (distance / self.rayleigh_range_1_x) ** 2)
        w_y = self.waist_0_y * sqrt(1.0 + (distance / self.rayleigh_range_1_y) ** 2)
        return w_x, w_y

    def curvature_radius_at(self, distance: float) -> float:
        if isclose(distance, 0.0, abs_tol=1e-12):
            return inf
        return distance * (1.0 + (self.rayleigh_range_1 / distance) ** 2)

    def half_angle_for_containment(self, containment_fraction: float) -> float:
        if containment_fraction in self.encircled_half_angles:
            return self.encircled_half_angles[containment_fraction]
        xi_eta = compute_lg_encircled_energy_xi(
            containment_fraction, p=self.p, l=self.l
        )
        return self.theta_0 * sqrt(0.5 * xi_eta)

    def radius_for_containment(
        self, containment_fraction: float, distance: float
    ) -> float:
        xi_eta = compute_lg_encircled_energy_xi(
            containment_fraction, p=self.p, l=self.l
        )
        w_x, w_y = self.beam_radii_xy_at(distance)
        return max(w_x, w_y) * sqrt(0.5 * xi_eta)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "gamma": self.gamma,
            "beta": self.beta,
            "incidence_angle_rad": self.incidence_angle,
            "reflection_angle_rad": self.reflection_angle,
            "a_0": self.a_0,
            "a_rms": self.a_rms,
            "doppler_factor_linear": self.doppler_factor_linear,
            "doppler_factor": self.doppler_factor,
            "wavelength_0": self.wavelength_0,
            "wavelength_1": self.wavelength_1,
            "wavelength_1_nm": au_length_to_meters(self.wavelength_1) * 1e9,
            "omega_0": self.omega_0,
            "omega_1": self.omega_1,
            "photon_energy_ev": self.photon_energy_ev,
            "waist_0": self.waist_0,
            "waist_0_x": self.waist_0_x,
            "waist_0_y": self.waist_0_y,
            "radial_index": self.p,
            "azimuthal_index": self.l,
            "rayleigh_range_0": self.rayleigh_range_0,
            "rayleigh_range_1": self.rayleigh_range_1,
            "theta_0_rad": self.theta_0,
            "theta_d4sigma_rad": self.theta_d4sigma,
            "theta_d4sigma_x_rad": self.theta_d4sigma_x,
            "theta_d4sigma_y_rad": self.theta_d4sigma_y,
            "encircled_half_angles_rad": {
                _format_containment_key(k): v
                for k, v in self.encircled_half_angles.items()
            },
            "theta_rel_rad": self.theta_rel,
            "crossover_waist": self.crossover_waist,
            "is_coherent_narrowed": self.is_coherent_narrowed,
            "is_paraxial_valid": self.is_paraxial_valid,
        }


def compute_paraxial_scaling(
    laser_parameters: BeamProfile | Any,
    gamma: float,
    *,
    incidence_angle: float = 0.0,
    a_rms_override: float | None = None,
    a_rms_mode: Literal["peak", "intensity-weighted"] = "peak",
    containment_fractions: tuple[float, ...] = DEFAULT_CONTAINMENT_FRACTIONS,
) -> ParaxialScalingResult:
    """Computes analytical paraxial radiation-cone scaling, Doppler upshift,
    encircled-energy quantiles, and coherent-vs-incoherent crossover metrics.
    """
    if gamma < 1.0:
        raise ValueError(f"gamma must satisfy gamma >= 1, got {gamma}")

    beam = _resolve_beam(laser_parameters)
    is_lg = isinstance(beam, LaguerreGaussBeam)
    p = beam.radial_index if is_lg else 0
    l = beam.azimuthal_index if is_lg else 0
    w_0 = float(beam.waist_radius)
    wavelength_0 = float(beam.wavelength)
    omega_0 = float(beam.frequency)
    a_0 = float(beam.a_0)

    a_rms = (
        abs(float(a_rms_override))
        if a_rms_override is not None
        else compute_effective_a_rms(a_0, p=p, l=l, is_lg=is_lg, mode=a_rms_mode)
    )

    beta = sqrt(1.0 - 1.0 / (gamma**2))
    theta_in_prime, theta_re, d0, profile_tilt = (
        compute_relativistic_reflection_parameters(gamma, incidence_angle)
    )
    doppler = compute_doppler_shift_factor(
        gamma, m_e, q, a_rms, incidence_angle=incidence_angle
    )

    wavelength_1 = wavelength_0 / doppler
    omega_1 = omega_0 * doppler
    photon_energy_ev = omega_1 * HARTREE_TO_EV

    cos_in = cos(incidence_angle)
    cos_re = cos(theta_re)
    if cos_in <= 0.0:
        raise ValueError(
            f"Grazing incidence cos(theta_in) <= 0 is unsupported, got {incidence_angle}"
        )
    w_0_x = w_0 * (cos_re / cos_in)
    w_0_y = w_0

    z_r0 = (pi * w_0**2) / wavelength_0
    z_r1 = (pi * w_0**2) / wavelength_1
    z_r1_x = (pi * w_0_x**2) / wavelength_1
    z_r1_y = (pi * w_0_y**2) / wavelength_1

    theta_0 = wavelength_1 / (pi * w_0)
    mode_factor = sqrt(float(beam.mode_order()))
    theta_d4sigma = theta_0 * mode_factor
    theta_d4sigma_x = (wavelength_1 / (pi * w_0_x)) * mode_factor
    theta_d4sigma_y = theta_0 * mode_factor

    encircled = {
        eta: theta_0 * sqrt(0.5 * compute_lg_encircled_energy_xi(eta, p=p, l=l))
        for eta in containment_fractions
    }

    theta_rel = sqrt(1.0 + a_rms**2) / gamma
    crossover_waist = (wavelength_0 * mode_factor) / (pi * doppler * theta_rel)

    return ParaxialScalingResult(
        gamma=float(gamma),
        beta=beta,
        incidence_angle=float(incidence_angle),
        theta_in_mirror_frame=theta_in_prime,
        reflection_angle=theta_re,
        profile_tilt_angle=profile_tilt,
        a_0=a_0,
        a_rms=a_rms,
        doppler_factor_linear=d0,
        doppler_factor=doppler,
        wavelength_0=wavelength_0,
        omega_0=omega_0,
        wavelength_1=wavelength_1,
        omega_1=omega_1,
        photon_energy_ev=photon_energy_ev,
        waist_0=w_0,
        waist_0_x=w_0_x,
        waist_0_y=w_0_y,
        p=p,
        l=l,
        is_lg=is_lg,
        rayleigh_range_0=z_r0,
        rayleigh_range_1=z_r1,
        rayleigh_range_1_x=z_r1_x,
        rayleigh_range_1_y=z_r1_y,
        theta_0=theta_0,
        theta_d4sigma=theta_d4sigma,
        theta_d4sigma_x=theta_d4sigma_x,
        theta_d4sigma_y=theta_d4sigma_y,
        encircled_half_angles=encircled,
        theta_rel=theta_rel,
        crossover_waist=crossover_waist,
        is_coherent_narrowed=(w_0 > crossover_waist),
        is_paraxial_valid=(
            theta_d4sigma < 0.3 and doppler > 1.0 and wavelength_1 < 0.5 * w_0
        ),
    )


@dataclass(frozen=True)
class HankelDiffractionResult:
    "Semi-analytical 1D Hankel diffraction radiation profile and cone metrics."

    angles_rad: np.ndarray
    field_amplitude: np.ndarray
    intensity: np.ndarray
    normalized_intensity: np.ndarray
    encircled_energy_cdf: np.ndarray
    theta_d4sigma: float
    encircled_half_angles: dict[float, float]
    airy_peak_angles: np.ndarray
    airy_null_angles: np.ndarray
    peak_nonlinear_phase_rad: float
    clipping_ratio: float
    bunch_radius: float

    def half_angle_for_containment(self, containment_fraction: float) -> float:
        if containment_fraction in self.encircled_half_angles:
            return self.encircled_half_angles[containment_fraction]
        if not (0.0 < containment_fraction < 1.0):
            raise ValueError(
                f"containment_fraction must lie in (0, 1), got {containment_fraction}"
            )
        return float(
            np.interp(containment_fraction, self.encircled_energy_cdf, self.angles_rad)
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "bunch_radius": self.bunch_radius,
            "clipping_ratio": self.clipping_ratio,
            "peak_nonlinear_phase_rad": self.peak_nonlinear_phase_rad,
            "theta_d4sigma_rad": self.theta_d4sigma,
            "encircled_half_angles_rad": {
                _format_containment_key(k): v
                for k, v in self.encircled_half_angles.items()
            },
            "airy_peak_angles_rad": self.airy_peak_angles.tolist(),
            "airy_null_angles_rad": self.airy_null_angles.tolist(),
        }


def _evaluate_temporal_pulse_samples(
    envelope: PulseEnvelope,
    num_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds a Gauss-Legendre integration grid over retarded phase ``phi`` returning
    ``(phi_nodes, weights, g_vals, cumulative_g_sq)``.
    """
    phi_min, phi_max = envelope.sample_window()
    t_gl, w_gl = np.polynomial.legendre.leggauss(num_nodes)
    half_span = 0.5 * (phi_max - phi_min)
    phi_nodes = 0.5 * (phi_max + phi_min) + half_span * t_gl
    weights = half_span * w_gl

    g_vals = envelope.evaluate_numpy(phi_nodes)
    g_sq = np.square(g_vals)
    cum = np.zeros_like(phi_nodes)
    if len(phi_nodes) > 1:
        seg_avg = 0.5 * (g_sq[:-1] + g_sq[1:]) * np.diff(phi_nodes)
        cum[1:] = np.cumsum(seg_avg)
    return phi_nodes, weights, g_vals, cum


def compute_hankel_diffraction(
    laser_parameters: BeamProfile | Any,
    gamma: float,
    bunch_radius: float,
    *,
    pulse_parameters: PulseEnvelope | Any | None = None,
    incidence_angle: float = 0.0,
    theta_max: float | None = None,
    num_angles: int = 512,
    num_radial_nodes: int = 128,
    include_nonlinear_phase: bool = True,
    temporal_average: bool = False,
    num_temporal_nodes: int = 48,
    include_relativistic_envelope: bool = True,
    bunch_thickness: float = 0.0,
    num_electrons_for_thickness: int | None = None,
    containment_fractions: tuple[float, ...] = DEFAULT_CONTAINMENT_FRACTIONS,
) -> HankelDiffractionResult:
    """Computes semi-analytical 1D ``|l|``-th order Hankel far-field diffraction pattern."""
    if bunch_radius <= 0.0:
        raise ValueError(f"bunch_radius must be positive, got {bunch_radius}")
    if num_angles < 16:
        raise ValueError(f"num_angles must be >= 16, got {num_angles}")
    if bunch_thickness < 0.0:
        raise ValueError(f"bunch_thickness must be >= 0, got {bunch_thickness}")

    paraxial = compute_paraxial_scaling(
        laser_parameters,
        gamma,
        incidence_angle=incidence_angle,
        containment_fractions=containment_fractions,
    )
    w_0 = paraxial.waist_0
    p = paraxial.p
    abs_l = abs(paraxial.l)
    k_1 = (2.0 * pi) / paraxial.wavelength_1

    resolved_env = (
        _resolve_envelope(pulse_parameters) if pulse_parameters is not None else None
    )
    t_g = (
        compute_pulse_energy_integral(resolved_env)
        if resolved_env is not None
        else 0.75 * (6.0 * (2.0 * pi) / paraxial.omega_0)
    )

    peak_a_rms_sq = paraxial.a_rms**2
    peak_nl_est = (
        0.5
        * (paraxial.doppler_factor / paraxial.doppler_factor_linear)
        * paraxial.omega_0
        * t_g
        * peak_a_rms_sq
        if include_nonlinear_phase and paraxial.a_0 > 0.0
        else 0.0
    )

    if theta_max is None:
        theta_airy = 1.22 * paraxial.wavelength_1 / (2.0 * bunch_radius)
        theta_nl = peak_nl_est / max(k_1 * min(bunch_radius, w_0), 1e-12)
        theta_99 = paraxial.half_angle_for_containment(0.99)
        theta_max_val = min(
            0.49 * pi,
            max(
                4.0 * theta_99,
                6.0 * theta_airy + 2.5 * paraxial.theta_d4sigma,
                4.0 * theta_nl + 3.0 * paraxial.theta_d4sigma,
            ),
        )
    else:
        if not (0.0 < theta_max <= 0.5 * pi):
            raise ValueError(f"theta_max must lie in (0, pi/2], got {theta_max}")
        theta_max_val = float(theta_max)

    bessel_arg_max = k_1 * bunch_radius * sin(theta_max_val)
    n_r = min(
        1024,
        max(
            num_radial_nodes,
            int(2.5 * bessel_arg_max / pi) + 64,
            4 * p + 2 * abs_l + 64,
        ),
    )

    xi_gl, w_gl = np.polynomial.legendre.leggauss(n_r)
    r_nodes = 0.5 * bunch_radius * (xi_gl + 1.0)
    w_r = 0.5 * bunch_radius * w_gl

    u_r = compute_lg_radial_envelope(
        r_nodes, w_0, p=p, l=paraxial.l, is_lg=paraxial.is_lg
    )
    a_rms_sq_r = 0.5 * np.square(paraxial.a_0 * u_r)

    if include_nonlinear_phase and paraxial.a_0 > 0.0:
        d_ratio = paraxial.doppler_factor / paraxial.doppler_factor_linear
        delta_phi_nl = 0.5 * d_ratio * paraxial.omega_0 * t_g * a_rms_sq_r
        peak_nl_phase = float(np.max(np.abs(delta_phi_nl)))
        if temporal_average:
            env = (
                resolved_env
                if resolved_env is not None
                else CosineSquaredPulse(
                    phi_0=6.0 * (2.0 * pi) / paraxial.omega_0,
                    tau_0=6.0 * (2.0 * pi) / paraxial.omega_0,
                )
            )
            phi_t, w_t, g_t, cum_g_sq = _evaluate_temporal_pulse_samples(
                env, num_temporal_nodes
            )
            phi_mid = 0.5 * (phi_t[0] + phi_t[-1])
            detuning = (d_ratio - 1.0) * paraxial.omega_0 * (phi_t - phi_mid)
            phase_tr = detuning[:, None] + d_ratio * paraxial.omega_0 * np.outer(
                cum_g_sq, a_rms_sq_r
            )
            norm_t = float(np.sum(w_t * g_t))
            temporal_factor = ((w_t * g_t) @ np.exp(1j * phase_tr)) / max(norm_t, 1e-30)
            source_r = u_r * temporal_factor
        else:
            source_r = u_r * np.exp(1j * delta_phi_nl)
    else:
        peak_nl_phase = 0.0
        source_r = u_r.astype(np.complex128)

    angles = np.linspace(0.0, theta_max_val, num_angles, dtype=np.float64)
    kernel = jv(abs_l, k_1 * np.outer(np.sin(angles), r_nodes))
    field_theta = ((-1j) ** abs_l) * (kernel @ (w_r * r_nodes * source_r))

    if include_relativistic_envelope:
        gamma_eff = paraxial.gamma / sqrt(1.0 + paraxial.a_rms**2)
        if gamma_eff > 1.0:
            beta_eff = sqrt(1.0 - 1.0 / (gamma_eff**2))
            cos_theta = np.cos(angles)
            denom = np.maximum(1.0 - beta_eff * cos_theta, 1e-12)
            cos_theta_prime = np.clip((cos_theta - beta_eff) / denom, -1.0, 1.0)
            rel_env = np.power((1.0 - beta_eff) / denom, 1.5) * np.sqrt(
                0.5 * (1.0 + np.square(cos_theta_prime))
            )
            field_theta = field_theta * rel_env

    intensity = np.square(np.abs(field_theta))
    if bunch_thickness > 0.0:
        if num_electrons_for_thickness is not None:
            coh = compute_longitudinal_coherence_factor(
                angles,
                paraxial.wavelength_0,
                paraxial.gamma,
                bunch_thickness,
                num_electrons_for_thickness,
                incidence_angle=incidence_angle,
                a_rms=paraxial.a_rms,
            )
        else:
            coh = np.square(
                np.abs(
                    compute_longitudinal_form_factor(
                        angles,
                        paraxial.wavelength_0,
                        paraxial.gamma,
                        bunch_thickness,
                        incidence_angle=incidence_angle,
                        a_rms=paraxial.a_rms,
                    )
                )
            )
        intensity = intensity * coh

    peak_intensity = float(np.max(intensity))
    normalized_intensity = (
        intensity / peak_intensity if peak_intensity > 0.0 else np.zeros_like(intensity)
    )

    integrand = intensity * np.sin(angles)
    dtheta = np.diff(angles)
    seg_areas = 0.5 * (integrand[:-1] + integrand[1:]) * dtheta
    cum_energy = np.concatenate(([0.0], np.cumsum(seg_areas)))
    total_energy = float(cum_energy[-1])
    if total_energy > 0.0:
        cdf = np.clip(cum_energy / total_energy, 0.0, 1.0)
        cdf[-1] = 1.0
        r2_avg = float(
            np.trapezoid(np.square(angles) * integrand, angles) / total_energy
        )
        theta_d4sigma = sqrt(2.0 * max(r2_avg, 0.0))
    else:
        cdf = np.zeros_like(angles)
        theta_d4sigma = 0.0

    encircled = {
        eta: float(np.interp(eta, cdf, angles)) for eta in containment_fractions
    }

    peak_indices, _ = find_peaks(normalized_intensity, prominence=1e-4)
    null_indices, _ = find_peaks(-normalized_intensity, prominence=1e-4)
    airy_nulls = angles[null_indices]
    airy_nulls = airy_nulls[normalized_intensity[null_indices] < 0.25]

    return HankelDiffractionResult(
        angles_rad=angles,
        field_amplitude=field_theta,
        intensity=intensity,
        normalized_intensity=normalized_intensity,
        encircled_energy_cdf=cdf,
        theta_d4sigma=theta_d4sigma,
        encircled_half_angles=encircled,
        airy_peak_angles=angles[peak_indices],
        airy_null_angles=airy_nulls,
        peak_nonlinear_phase_rad=peak_nl_phase,
        clipping_ratio=bunch_radius / w_0,
        bunch_radius=float(bunch_radius),
    )


@dataclass(frozen=True)
class ConeMetrics:
    "Measured radiation-cone widths, encircled-energy quantiles, and radial profile."

    detector_distance: float
    centroid_x: float
    centroid_y: float
    sigma_x: float
    sigma_y: float
    rms_radius: float
    ellipticity: float
    theta_d4sigma: float
    theta_d4sigma_x: float
    theta_d4sigma_y: float
    encircled_radii: dict[float, float]
    encircled_half_angles: dict[float, float]
    effective_waist: float
    total_spectral_energy: float
    radial_profile_angles: np.ndarray
    radial_profile_intensity: np.ndarray
    radial_profile_cdf: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "detector_distance": self.detector_distance,
            "centroid_x": self.centroid_x,
            "centroid_y": self.centroid_y,
            "sigma_x": self.sigma_x,
            "sigma_y": self.sigma_y,
            "rms_radius": self.rms_radius,
            "ellipticity": self.ellipticity,
            "theta_d4sigma_rad": self.theta_d4sigma,
            "theta_d4sigma_x_rad": self.theta_d4sigma_x,
            "theta_d4sigma_y_rad": self.theta_d4sigma_y,
            "encircled_radii": {
                _format_containment_key(k): v for k, v in self.encircled_radii.items()
            },
            "encircled_half_angles_rad": {
                _format_containment_key(k): v
                for k, v in self.encircled_half_angles.items()
            },
            "effective_waist": self.effective_waist,
            "total_spectral_energy": self.total_spectral_energy,
        }


def measure_radiation_cone(
    grid: DetectorGrid,
    electric_field: np.ndarray,
    omega: float,
    *,
    magnetic_field: np.ndarray | None = None,
    normal_vector: np.ndarray | tuple[float, float, float] | None = None,
    radial_index: int = 0,
    azimuthal_index: int = 0,
    containment_fractions: tuple[float, ...] = DEFAULT_CONTAINMENT_FRACTIONS,
    use_centroid: bool = True,
) -> ConeMetrics:
    """Measures empirical centroid, second-moment ``D4sigma`` half-angles,
    encircled-energy quantiles, and effective waist from simulated detector fields.
    """
    _ = omega
    E_arr = np.asarray(electric_field)
    E_2d = grid.reshape_to_grid(E_arr) if E_arr.ndim == 2 else E_arr
    if E_2d.shape != (*grid.grid_shape, 3):
        raise ValueError(
            f"electric_field reshaped to {E_2d.shape} does not match grid shape {(*grid.grid_shape, 3)}"
        )

    x = grid.local_coords_2d[:, :, 0]
    y = grid.local_coords_2d[:, :, 1]
    z = grid.local_coords_2d[:, :, 2]
    r_det = float(np.mean(np.abs(z)))
    if r_det <= 0.0:
        raise ValueError(f"Detector distance must be positive, got {r_det}")

    if magnetic_field is not None:
        B_arr = np.asarray(magnetic_field)
        B_2d = grid.reshape_to_grid(B_arr) if B_arr.ndim == 2 else B_arr
        if B_2d.shape != (*grid.grid_shape, 3):
            raise ValueError(
                f"magnetic_field reshaped to {B_2d.shape} does not match grid shape {(*grid.grid_shape, 3)}"
            )
        resolved_normal = grid.normal_local if normal_vector is None else normal_vector
        intensity = np.maximum(
            compute_spectral_energy_flux(E_2d, B_2d, normal_vector=resolved_normal), 0.0
        )
    else:
        cos_theta = r_det / np.sqrt(np.square(x) + np.square(y) + r_det**2)
        intensity = c * np.sum(np.square(np.abs(E_2d)), axis=-1) * cos_theta

    weights = grid.area_weights_2d * intensity
    total_energy = float(np.sum(weights))
    if total_energy <= 0.0:
        zeros = np.zeros(grid.grid_shape[0], dtype=np.float64)
        return ConeMetrics(
            detector_distance=r_det,
            centroid_x=0.0,
            centroid_y=0.0,
            sigma_x=0.0,
            sigma_y=0.0,
            rms_radius=0.0,
            ellipticity=1.0,
            theta_d4sigma=0.0,
            theta_d4sigma_x=0.0,
            theta_d4sigma_y=0.0,
            encircled_radii={eta: 0.0 for eta in containment_fractions},
            encircled_half_angles={eta: 0.0 for eta in containment_fractions},
            effective_waist=0.0,
            total_spectral_energy=0.0,
            radial_profile_angles=zeros,
            radial_profile_intensity=zeros,
            radial_profile_cdf=zeros,
        )

    x_c = float(np.sum(weights * x) / total_energy)
    y_c = float(np.sum(weights * y) / total_energy)
    dx = x - (x_c if use_centroid else 0.0)
    dy = y - (y_c if use_centroid else 0.0)

    var_x = max(float(np.sum(weights * np.square(dx)) / total_energy), 0.0)
    var_y = max(float(np.sum(weights * np.square(dy)) / total_energy), 0.0)
    sigma_x = sqrt(var_x)
    sigma_y = sqrt(var_y)
    r2_mean = var_x + var_y
    rms_radius = sqrt(r2_mean)
    ellipticity = sigma_x / sigma_y if sigma_y > 0.0 else 1.0

    theta_d4sigma = sqrt(2.0 * r2_mean) / r_det
    theta_d4sigma_x = (2.0 * sigma_x) / r_det
    theta_d4sigma_y = (2.0 * sigma_y) / r_det
    mode_order = 2 * radial_index + abs(azimuthal_index) + 1
    effective_waist = sqrt((2.0 * r2_mean) / float(mode_order))

    centered = sqrt(x_c**2 + y_c**2) <= 0.05 * max(rms_radius, 1e-12)
    if grid.is_polar and centered and isinstance(grid.parameters, DiskDetector):
        r_1d = np.hypot(x[:, 0], y[:, 0])
        order = np.argsort(r_1d)
        r_sorted = r_1d[order]
        i_rad = np.mean(intensity, axis=1)[order]
        p_rad = 2.0 * pi * r_sorted * i_rad

        r_outer = float(grid.parameters.radius)
        if r_sorted[-1] < r_outer:
            p_outer = float(
                PchipInterpolator(r_sorted, p_rad, extrapolate=True)(r_outer)
            )
            r_nodes = np.concatenate(([0.0], r_sorted, [r_outer]))
            p_nodes = np.concatenate(([0.0], p_rad, [max(p_outer, 0.0)]))
        else:
            r_nodes = np.concatenate(([0.0], r_sorted))
            p_nodes = np.concatenate(([0.0], p_rad))

        pchip = PchipInterpolator(r_nodes, np.maximum(p_nodes, 0.0))
        antideriv = pchip.antiderivative()
        r_fine = np.linspace(0.0, r_outer, 1024, dtype=np.float64)
        cdf_fine = np.maximum(antideriv(r_fine), 0.0)
        cdf_total = float(cdf_fine[-1])
        if cdf_total > 0.0:
            cdf_fine = np.clip(cdf_fine / cdf_total, 0.0, 1.0)
            cdf_fine[-1] = 1.0
        else:
            cdf_fine = np.zeros_like(r_fine)

        encircled_radii = {
            eta: float(np.interp(eta, cdf_fine, r_fine))
            for eta in containment_fractions
        }
        profile_angles = np.arctan(r_sorted / r_det)
        profile_intensity = i_rad
        profile_cdf = np.interp(r_sorted, r_fine, cdf_fine)
    else:
        r_flat = np.hypot(dx, dy).reshape(-1)
        w_flat = weights.reshape(-1)
        order = np.argsort(r_flat)
        r_sorted = r_flat[order]
        w_sorted = w_flat[order]
        cdf_mid = (np.cumsum(w_sorted) - 0.5 * w_sorted) / total_energy
        r_cdf = np.concatenate(([0.0], r_sorted, [r_sorted[-1]]))
        cdf_vals = np.concatenate(([0.0], np.clip(cdf_mid, 0.0, 1.0), [1.0]))
        encircled_radii = {
            eta: float(np.interp(eta, cdf_vals, r_cdf)) for eta in containment_fractions
        }

        r_max = float(r_sorted[-1])
        n_bins = min(48, max(16, int(sqrt(len(r_flat))) // 2))
        edges = np.linspace(0.0, r_max, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_idx = np.clip(np.digitize(r_flat, edges) - 1, 0, n_bins - 1)
        area_flat = grid.area_weights_2d.reshape(-1)
        bin_area = np.bincount(bin_idx, weights=area_flat, minlength=n_bins)
        bin_energy = np.bincount(bin_idx, weights=w_flat, minlength=n_bins)
        valid = bin_area > 0.0
        profile_angles = np.arctan(centers[valid] / r_det)
        profile_intensity = bin_energy[valid] / bin_area[valid]
        cum_bin = np.cumsum(bin_energy[valid]) / total_energy
        profile_cdf = np.clip(cum_bin, 0.0, 1.0)

    encircled_angles = {
        eta: atan(radius_val / r_det) for eta, radius_val in encircled_radii.items()
    }

    return ConeMetrics(
        detector_distance=r_det,
        centroid_x=x_c,
        centroid_y=y_c,
        sigma_x=sigma_x,
        sigma_y=sigma_y,
        rms_radius=rms_radius,
        ellipticity=ellipticity,
        theta_d4sigma=theta_d4sigma,
        theta_d4sigma_x=theta_d4sigma_x,
        theta_d4sigma_y=theta_d4sigma_y,
        encircled_radii=encircled_radii,
        encircled_half_angles=encircled_angles,
        effective_waist=effective_waist,
        total_spectral_energy=total_energy,
        radial_profile_angles=profile_angles,
        radial_profile_intensity=profile_intensity,
        radial_profile_cdf=profile_cdf,
    )


@dataclass(frozen=True)
class PowerLawFitResult:
    "Result of log-log power-law fit ``y = prefactor * prod_k x_k ** exponents[k]``."

    prefactor: float
    exponents: dict[str, float]
    r_squared: float
    max_relative_error: float
    predicted: np.ndarray


def fit_cone_scaling_power_law(
    records: list[dict[str, Any]],
    target_key: str = "theta_90_sim",
    feature_keys: tuple[str, ...] = ("gamma", "w0_lambda", "mode_factor"),
) -> PowerLawFitResult:
    """Fits an empirical power law ``y = C * prod_k x_k^{alpha_k}`` in log-log space."""
    valid_rows = [
        row
        for row in records
        if float(row.get(target_key, 0.0)) > 0.0
        and all(float(row.get(k, 0.0)) > 0.0 for k in feature_keys)
    ]
    if len(valid_rows) < 2:
        raise ValueError(
            f"Need at least 2 positive rows to fit power law for '{target_key}', got {len(valid_rows)}"
        )

    y = np.array([float(row[target_key]) for row in valid_rows], dtype=np.float64)
    log_y = np.log(y)

    active_keys: list[str] = []
    cols: list[np.ndarray] = []
    for key in feature_keys:
        col = np.array([float(row[key]) for row in valid_rows], dtype=np.float64)
        log_col = np.log(col)
        if np.ptp(log_col) > 1e-12:
            active_keys.append(key)
            cols.append(log_col)

    design = (
        np.column_stack([np.ones_like(log_y), *cols])
        if cols
        else np.ones((len(log_y), 1), dtype=np.float64)
    )
    coeffs, _, _, _ = np.linalg.lstsq(design, log_y, rcond=None)
    log_pred = design @ coeffs
    predicted = np.exp(log_pred)

    ss_res = float(np.sum(np.square(log_y - log_pred)))
    ss_tot = float(np.sum(np.square(log_y - np.mean(log_y))))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
    max_rel_err = float(np.max(np.abs(predicted - y) / y))

    exponents = {key: 0.0 for key in feature_keys}
    for key, val in zip(active_keys, coeffs[1:], strict=True):
        exponents[key] = float(val)

    return PowerLawFitResult(
        prefactor=float(exp(float(coeffs[0]))),
        exponents=exponents,
        r_squared=float(r_squared),
        max_relative_error=max_rel_err,
        predicted=predicted,
    )


def fit_nonlinear_a0_correction(
    a_0_values: np.ndarray, theta_values: np.ndarray
) -> tuple[float, float, float]:
    """Fits ``theta(a_0) = theta_0 * (1 + c_a * a_0^2)`` via linear least squares."""
    a0 = np.asarray(a_0_values, dtype=np.float64)
    theta = np.asarray(theta_values, dtype=np.float64)
    if a0.shape != theta.shape or len(a0) < 2:
        raise ValueError(
            "a_0_values and theta_values must match in shape with >= 2 points"
        )

    design = np.column_stack((np.ones_like(a0), np.square(a0)))
    coeffs, _, _, _ = np.linalg.lstsq(design, theta, rcond=None)
    theta_0_fit = float(coeffs[0])
    c_a = float(coeffs[1] / theta_0_fit) if abs(theta_0_fit) > 1e-30 else 0.0

    pred = design @ coeffs
    ss_res = float(np.sum(np.square(theta - pred)))
    ss_tot = float(np.sum(np.square(theta - np.mean(theta))))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
    return theta_0_fit, c_a, float(r_squared)


@dataclass(frozen=True)
class RadialSpectrumSetup:
    """Resolved radial-line detector coordinates, frequency grid, and dressed
    reference scales ``(omega_1, theta_star)``.
    """

    enabled: bool
    omega_1: float
    theta_star: float
    radial_line: RadialLineGrid | None
    lab_positions: np.ndarray
    frequencies: np.ndarray


def prepare_radial_spectrum_setup(
    laser_parameters: BeamProfile | Any,
    gamma: float,
    detector_distance: float,
    default_max_radius: float,
    default_frequencies: np.ndarray,
    *,
    incidence_angle: float = 0.0,
    reflection_angle: float = 0.0,
    direction: int = -1,
    enabled: bool = False,
    num_angles: int = 64,
    max_angle_theta_star: float | None = None,
    num_frequencies: int | None = None,
    min_omega_ratio: float | None = None,
    max_omega_ratio: float | None = None,
    azimuth_deg: float = 0.0,
) -> RadialSpectrumSetup:
    """Builds the radial-line detector geometry and frequency grid for saving
    ``radial_spectrum.npz`` with dressed ``omega_1`` and ``theta_* = lambda_1 / (pi * w_0)``.
    """
    paraxial = compute_paraxial_scaling(
        laser_parameters,
        gamma,
        incidence_angle=incidence_angle,
    )
    omega_1_ref = paraxial.omega_1
    theta_star = paraxial.theta_0

    if not enabled:
        return RadialSpectrumSetup(
            enabled=False,
            omega_1=omega_1_ref,
            theta_star=theta_star,
            radial_line=None,
            lab_positions=np.zeros((0, 3), dtype=np.float64),
            frequencies=np.zeros((0,), dtype=np.float64),
        )

    if max_angle_theta_star is not None:
        if max_angle_theta_star <= 0.0:
            raise ValueError(
                f"max_angle_theta_star must be positive, got {max_angle_theta_star}"
            )
        max_angle_rad = max_angle_theta_star * theta_star
        if max_angle_rad >= 0.5 * pi:
            raise ValueError(
                f"Requested max radial angle {max_angle_rad:.3f} rad >= pi/2 cannot lie on a flat screen."
            )
        max_radius = detector_distance * tan(max_angle_rad)
    else:
        max_radius = float(default_max_radius)

    radial_line = RadialLineDetector(
        max_radius=max_radius,
        num_angles=num_angles,
        azimuth_rad=radians(azimuth_deg),
    ).build_line(
        distance=detector_distance,
        reflection_angle=reflection_angle,
        direction=direction,
    )

    default_freqs = np.asarray(default_frequencies, dtype=np.float64)
    n_freq = len(default_freqs) if num_frequencies is None else num_frequencies
    if n_freq < 2:
        raise ValueError(f"radial spectrum num_frequencies must be >= 2, got {n_freq}")

    if min_omega_ratio is not None or max_omega_ratio is not None:
        w_min = (
            min_omega_ratio * omega_1_ref
            if min_omega_ratio is not None
            else float(default_freqs[0])
        )
        w_max = (
            max_omega_ratio * omega_1_ref
            if max_omega_ratio is not None
            else float(default_freqs[-1])
        )
        if w_min <= 0.0 or w_max <= w_min:
            raise ValueError(
                f"Expected 0 < min_omega < max_omega, got ({w_min}, {w_max})"
            )
        radial_frequencies = np.linspace(w_min, w_max, n_freq, dtype=np.float64)
    elif num_frequencies is not None:
        radial_frequencies = np.linspace(
            float(default_freqs[0]), float(default_freqs[-1]), n_freq, dtype=np.float64
        )
    else:
        radial_frequencies = default_freqs.copy()

    return RadialSpectrumSetup(
        enabled=True,
        omega_1=omega_1_ref,
        theta_star=theta_star,
        radial_line=radial_line,
        lab_positions=radial_line.lab_positions,
        frequencies=radial_frequencies,
    )


__all__ = [
    "DEFAULT_CONTAINMENT_FRACTIONS",
    "ConeMetrics",
    "HankelDiffractionResult",
    "ParaxialScalingResult",
    "PowerLawFitResult",
    "RadialSpectrumSetup",
    "compute_effective_a_rms",
    "compute_hankel_diffraction",
    "compute_lg_encircled_energy_cdf",
    "compute_lg_encircled_energy_xi",
    "compute_lg_radial_envelope",
    "compute_longitudinal_coherence_factor",
    "compute_longitudinal_form_factor",
    "compute_paraxial_scaling",
    "fit_cone_scaling_power_law",
    "fit_nonlinear_a0_correction",
    "measure_radiation_cone",
    "prepare_radial_spectrum_setup",
]
