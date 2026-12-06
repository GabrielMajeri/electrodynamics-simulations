from dataclasses import dataclass
from math import atan, cos, exp, factorial, inf, isclose, pi, radians, sin, sqrt, tan
from typing import Any, Literal

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks
from scipy.special import eval_genlaguerre, gammainc, gammaincinv, jv, roots_genlaguerre

from electrodynamics.beams import GaussianBeamParameters, LaguerreGaussBeamParameters
from electrodynamics.constants import (
    AU_INTENSITY_TO_W_CM2,
    BOHR_RADIUS_M,
    ELECTRON_CHARGE,
    ELECTRON_MASS,
    HARTREE_TO_EV,
    SPEED_OF_LIGHT,
    au_length_to_meters,
)
from electrodynamics.detector import (
    AnyDetectorParameters,
    DetectorGrid,
    DetectorParameters,
    DetectorShape,
    DiskDetectorParameters,
    RadialLineGrid,
    RadialSampling,
    build_detector_grid,
    build_radial_detector_line,
)
from electrodynamics.energy import (
    compute_beam_transverse_intensity_normalized,
    compute_incident_beam_interception_fraction,
    compute_pulse_energy_integral,
    compute_spectral_energy_flux,
    compute_thin_sheet_reflectivity,
)
from electrodynamics.fields import (
    compute_doppler_shift_factor,
    compute_relativistic_reflection_parameters,
)
from electrodynamics.initial_conditions import generate_initial_positions_on_thin_sheet
from electrodynamics.pulse import (
    CosineSquaredPulseParameters,
    GaussianPulseParameters,
    PulseWithFlatPeakParameters,
)

c = SPEED_OF_LIGHT
m_e = ELECTRON_MASS
q = ELECTRON_CHARGE

DEFAULT_CONTAINMENT_FRACTIONS: tuple[float, ...] = (0.5, 0.865, 0.9, 0.95, 0.99)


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
    """Evaluates the dimensionless radial spatial amplitude ``u(r) / E_0`` at the beam waist ``z = 0``.

    Preserves the repository's intentional normalization difference:
    - ``is_lg=True`` (``LaguerreGaussBeamParameters``): includes ``sqrt(2 * p! / (p + |l|)!)``.
    - ``is_lg=False`` (``GaussianBeamParameters``): omits ``sqrt(2)`` (returns ``exp(-r^2 / w_0^2)``).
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
    """Computes the cycle-averaged RMS dimensionless vector potential ``a_rms``
    for the codebase's unit-norm ``Polarization`` convention (``|p_x|^2 + |p_y|^2 = 1``).

    Since ``<|E_perp|^2>_cycle = 0.5 * |u(r)|^2`` for both linear and circular
    unit-norm Jones vectors, ``a_rms(r) = a_0 * |u(r) / E_0| / sqrt(2)``.
    """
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
    """Evaluates the exact normalized radial power CDF of an ``LG_{p, l}`` mode:
      ``F_{p,l}(xi) = (p! / (p + |l|)!) * int_0^xi t^|l| * exp(-t) * [L_p^|l|(t)]^2 dt``
    where ``xi = 2 * r^2 / w^2``.
    """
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
    """Solves ``F_{p,l}(xi_eta) = eta`` for the dimensionless radius squared ``xi_eta = 2 * r_eta^2 / w^2``."""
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
    """Computes the coherent longitudinal bunch-thickness amplitude form factor ``F_z(theta)``.

    Using equal-phase collision kinematics for a cold sheet of thickness ``L_z``
    moving along ``-z`` against a beam incident at ``theta_in``, the retarded phase
    difference per unit lab thickness is:
      ``q_z(theta) = k_1 * (cos(theta_in) + cos(theta_re) * cos(theta)) / (1 + beta * cos(theta_in))``
    where ``theta`` is measured relative to the reflected axis ``k_re_hat``.
    On axis (``theta = 0``) at normal incidence (``theta_in = 0``), ``q_z(0) = 2 * k_1 / (1 + beta) = k_0 + k_1``.
    Returns ``sinc(q_z * L_z / (2 * pi)) = sin(q_z * L_z / 2) / (q_z * L_z / 2)``.
    """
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
    """Returns the finite-thickness intensity multiplier relative to an ideal ``N_e^2`` thin sheet:
    ``I(theta) / I_thin(theta) = |F_z(theta)|^2 + (1 - |F_z(theta)|^2) / N_e``.
    """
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
        "Returns the isotropic reflected beam waist ``w_1(R)`` at axial distance ``R``."
        return self.waist_0 * sqrt(1.0 + (distance / self.rayleigh_range_1) ** 2)

    def beam_radii_xy_at(self, distance: float) -> tuple[float, float]:
        "Returns oblique foreshortened transverse beam waists ``(w_1x(R), w_1y(R))``."
        w_x = self.waist_0_x * sqrt(1.0 + (distance / self.rayleigh_range_1_x) ** 2)
        w_y = self.waist_0_y * sqrt(1.0 + (distance / self.rayleigh_range_1_y) ** 2)
        return w_x, w_y

    def curvature_radius_at(self, distance: float) -> float:
        "Returns the paraxial wavefront radius of curvature ``R_c(R)`` at distance ``R``."
        if isclose(distance, 0.0, abs_tol=1e-12):
            return inf
        return distance * (1.0 + (self.rayleigh_range_1 / distance) ** 2)

    def half_angle_for_containment(self, containment_fraction: float) -> float:
        "Returns the exact far-field LG encircled-energy half-angle ``theta_eta`` [rad]."
        if containment_fraction in self.encircled_half_angles:
            return self.encircled_half_angles[containment_fraction]
        xi_eta = compute_lg_encircled_energy_xi(
            containment_fraction, p=self.p, l=self.l
        )
        return self.theta_0 * sqrt(0.5 * xi_eta)

    def radius_for_containment(
        self, containment_fraction: float, distance: float
    ) -> float:
        "Returns the transverse detector radius capturing ``containment_fraction`` at ``distance``."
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
    laser_parameters: GaussianBeamParameters | LaguerreGaussBeamParameters,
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

    is_lg = isinstance(laser_parameters, LaguerreGaussBeamParameters)
    p = laser_parameters.radial_index if is_lg else 0
    l = laser_parameters.azimuthal_index if is_lg else 0
    w_0 = float(laser_parameters.waist_radius)
    wavelength_0 = float(laser_parameters.wavelength)
    omega_0 = float(laser_parameters.frequency)
    a_0 = abs(q) * float(laser_parameters.amplitude) / (m_e * c * omega_0)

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
    mode_factor = sqrt(2.0 * p + abs(l) + 1.0)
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
        "Interpolates the angular half-angle capturing ``containment_fraction`` of energy."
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
    pulse_parameters: GaussianPulseParameters,
    num_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds a Gauss-Legendre integration grid over retarded phase ``phi`` returning
    ``(phi_nodes, weights, g_vals, cumulative_g_sq)``.
    """
    phi_0 = float(pulse_parameters.phi_0)
    tau_0 = float(pulse_parameters.tau_0)
    if isinstance(pulse_parameters, CosineSquaredPulseParameters):
        phi_min = phi_0 - tau_0
        phi_max = phi_0 + tau_0
    elif isinstance(pulse_parameters, PulseWithFlatPeakParameters):
        phi_min = phi_0 - 4.0 * tau_0
        phi_max = phi_0 + pulse_parameters.peak_duration_periods * tau_0 + 4.0 * tau_0
    else:
        phi_min = phi_0 - 4.0 * tau_0
        phi_max = phi_0 + 4.0 * tau_0

    t_gl, w_gl = np.polynomial.legendre.leggauss(num_nodes)
    half_span = 0.5 * (phi_max - phi_min)
    phi_nodes = 0.5 * (phi_max + phi_min) + half_span * t_gl
    weights = half_span * w_gl

    if isinstance(pulse_parameters, CosineSquaredPulseParameters):
        in_pulse = np.abs(phi_nodes - phi_0) <= tau_0
        g_vals = np.where(
            in_pulse,
            np.square(np.cos((pi * (phi_nodes - phi_0)) / (2.0 * tau_0))),
            0.0,
        )
    elif isinstance(pulse_parameters, PulseWithFlatPeakParameters):
        s1 = (phi_nodes - phi_0) / tau_0
        s2 = (
            phi_nodes - pulse_parameters.peak_duration_periods * tau_0 - phi_0
        ) / tau_0
        g_vals = np.where(
            phi_nodes < phi_0,
            np.exp(-np.square(s1)),
            np.where(
                phi_nodes < phi_0 + pulse_parameters.peak_duration_periods * tau_0,
                1.0,
                np.exp(-np.square(s2)),
            ),
        )
    else:
        g_vals = np.exp(-np.square((phi_nodes - phi_0) / tau_0))

    # Cumulative integral C(phi_m) = int_{phi_min}^{phi_m} g(phi')^2 dphi'
    # approximated accurately on the Legendre nodes via weighted prefix midpoint sum
    g_sq = np.square(g_vals)
    cum = np.zeros_like(phi_nodes)
    if len(phi_nodes) > 1:
        seg_avg = 0.5 * (g_sq[:-1] + g_sq[1:]) * np.diff(phi_nodes)
        cum[1:] = np.cumsum(seg_avg)
    return phi_nodes, weights, g_vals, cum


def compute_hankel_diffraction(
    laser_parameters: GaussianBeamParameters | LaguerreGaussBeamParameters,
    gamma: float,
    bunch_radius: float,
    *,
    pulse_parameters: GaussianPulseParameters | None = None,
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
    """Computes the semi-analytical 1D ``|l|``-th order Hankel far-field diffraction
    pattern over an electron disk of radius ``bunch_radius``, accounting for finite
    aperture clipping, Airy rings, and nonlinear ponderomotive wavefront curvature.
    """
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
    t_g = (
        compute_pulse_energy_integral(pulse_parameters)
        if pulse_parameters is not None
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
            resolved_pulse = (
                pulse_parameters
                if pulse_parameters is not None
                else CosineSquaredPulseParameters(
                    phi_0=6.0 * (2.0 * pi) / paraxial.omega_0,
                    tau_0=6.0 * (2.0 * pi) / paraxial.omega_0,
                )
            )
            phi_t, w_t, g_t, cum_g_sq = _evaluate_temporal_pulse_samples(
                resolved_pulse, num_temporal_nodes
            )
            phi_mid = 0.5 * (phi_t[0] + phi_t[-1])
            detuning = (d_ratio - 1.0) * paraxial.omega_0 * (phi_t - phi_mid)
            # Phase screen over time: [num_t, num_r]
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


def _next_fft_friendly_even(min_value: int) -> int:
    "Returns the smallest even integer >= max(2, min_value) with prime factors in {2, 3, 5}."
    candidate = max(2, min_value)
    if candidate % 2 != 0:
        candidate += 1
    while True:
        x = candidate
        for factor in (2, 3, 5):
            while x % factor == 0:
                x //= factor
        if x == 1:
            return candidate
        candidate += 2


def _estimate_pulse_duration(
    pulse_parameters: GaussianPulseParameters | None, omega_0: float
) -> float:
    if pulse_parameters is None:
        return 12.0 * (2.0 * pi) / omega_0
    if isinstance(pulse_parameters, CosineSquaredPulseParameters):
        return 2.0 * float(pulse_parameters.tau_0)
    if isinstance(pulse_parameters, PulseWithFlatPeakParameters):
        return (4.0 + float(pulse_parameters.peak_duration_periods)) * float(
            pulse_parameters.tau_0
        )
    return 4.0 * float(pulse_parameters.tau_0)


@dataclass(frozen=True)
class DetectorPlacementRecommendation:
    "Recommended far-field detector geometry, resolution, and physical SI parameters."

    detector_shape: DetectorShape
    detector_parameters: AnyDetectorParameters
    distance_au: float
    distance_m: float
    distance_lambda0: float
    distance_rayleighs: float
    aperture_radius_au: float
    aperture_radius_mm: float
    aperture_radius_lambda0: float
    reflection_angle_rad: float
    reflection_angle_deg: float
    propagation_axis_lab: np.ndarray
    paraxial: ParaxialScalingResult
    hankel: HankelDiffractionResult
    containment_fraction: float
    min_far_field_distance_au: float
    is_far_field: bool
    interaction_length_au: float
    effective_source_radius_au: float

    def build_grid(self, direction: int = -1) -> DetectorGrid:
        "Constructs the ready-to-simulate ``DetectorGrid`` for this recommendation."
        return build_detector_grid(
            self.detector_parameters,
            distance=self.distance_au,
            reflection_angle=self.reflection_angle_rad,
            direction=direction,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "detector_shape": self.detector_shape,
            "detector_parameters": self.detector_parameters,
            "distance_au": self.distance_au,
            "distance_m": self.distance_m,
            "distance_lambda0": self.distance_lambda0,
            "distance_rayleighs": self.distance_rayleighs,
            "aperture_radius_au": self.aperture_radius_au,
            "aperture_radius_mm": self.aperture_radius_mm,
            "aperture_radius_lambda0": self.aperture_radius_lambda0,
            "reflection_angle_rad": self.reflection_angle_rad,
            "reflection_angle_deg": self.reflection_angle_deg,
            "propagation_axis_lab": self.propagation_axis_lab.tolist(),
            "containment_fraction": self.containment_fraction,
            "min_far_field_distance_au": self.min_far_field_distance_au,
            "is_far_field": self.is_far_field,
            "interaction_length_au": self.interaction_length_au,
            "effective_source_radius_au": self.effective_source_radius_au,
            "paraxial": self.paraxial.to_summary_dict(),
            "hankel": self.hankel.to_summary_dict(),
        }


def recommend_detector_placement(
    laser_parameters: GaussianBeamParameters | LaguerreGaussBeamParameters,
    gamma: float,
    bunch_radius: float,
    *,
    pulse_parameters: GaussianPulseParameters | None = None,
    incidence_angle: float = 0.0,
    bunch_thickness: float = 0.0,
    containment_fraction: float = 0.99,
    min_rayleighs: float = 12.0,
    fixed_distance_m: float | None = None,
    detector_shape: DetectorShape = "disk",
    radial_sampling: RadialSampling = "gauss-legendre",
    include_nonlinear_phase: bool = True,
    margin_factor: float = 1.25,
) -> DetectorPlacementRecommendation:
    """Recommends far-field detector distance, aperture radius, and sampling resolution
    for capturing ``containment_fraction`` of coherently scattered radiation.
    """
    if bunch_radius <= 0.0:
        raise ValueError(f"bunch_radius must be positive, got {bunch_radius}")
    if not (0.0 < containment_fraction < 1.0):
        raise ValueError(
            f"containment_fraction must lie in (0, 1), got {containment_fraction}"
        )
    if min_rayleighs <= 0.0:
        raise ValueError(f"min_rayleighs must be positive, got {min_rayleighs}")
    if margin_factor < 1.0:
        raise ValueError(f"margin_factor must be >= 1.0, got {margin_factor}")

    paraxial = compute_paraxial_scaling(
        laser_parameters,
        gamma,
        incidence_angle=incidence_angle,
    )
    hankel = compute_hankel_diffraction(
        laser_parameters,
        gamma,
        bunch_radius,
        pulse_parameters=pulse_parameters,
        incidence_angle=incidence_angle,
        include_nonlinear_phase=include_nonlinear_phase,
        bunch_thickness=bunch_thickness,
    )

    # Effective illuminated source radius avoids inflating Fraunhofer distance when R_b >> w_0
    r99_inc = paraxial.waist_0 * sqrt(
        0.5 * compute_lg_encircled_energy_xi(0.99, p=paraxial.p, l=paraxial.l)
    )
    r_source = min(bunch_radius, r99_inc)

    pulse_duration = _estimate_pulse_duration(pulse_parameters, paraxial.omega_0)
    interaction_length = (
        paraxial.beta
        * c
        * pulse_duration
        / (1.0 + paraxial.beta * cos(incidence_angle))
        + bunch_thickness
    )

    z_r1 = paraxial.rayleigh_range_1
    min_far_field = max(
        min_rayleighs * z_r1,
        (2.0 * min_rayleighs * (r_source**2)) / paraxial.wavelength_1,
        10.0 * interaction_length,
    )

    if fixed_distance_m is not None:
        if fixed_distance_m <= 0.0:
            raise ValueError(
                f"fixed_distance_m must be positive, got {fixed_distance_m}"
            )
        distance_au = fixed_distance_m / BOHR_RADIUS_M
    else:
        distance_au = min_far_field

    is_far_field = distance_au >= min_far_field - 1e-9

    r_parax = paraxial.radius_for_containment(containment_fraction, distance_au)
    theta_hankel = hankel.half_angle_for_containment(containment_fraction)
    r_hankel = distance_au * tan(min(theta_hankel, 1.45))
    aperture_radius_au = max(r_parax, margin_factor * r_hankel)

    n_phi = _next_fft_friendly_even(max(64, 16 * max(abs(paraxial.l), 1)))
    n_radial_features = (
        (paraxial.p + 1)
        + max(0, len(hankel.airy_peak_angles) - 1)
        + int(np.ceil(hankel.peak_nonlinear_phase_rad / pi))
    )
    n_r = max(32, min(192, ((16 * n_radial_features + 7) // 8) * 8))

    if detector_shape == "disk":
        det_params: AnyDetectorParameters = DiskDetectorParameters(
            radius=aperture_radius_au,
            num_radial=n_r,
            num_azimuthal=n_phi,
            radial_sampling=radial_sampling,
        )
    elif detector_shape == "rect":
        n_xy = _next_fft_friendly_even(max(64, min(256, max(2 * n_r, n_phi))))
        det_params = DetectorParameters(
            width=2.0 * aperture_radius_au,
            height=2.0 * aperture_radius_au,
            grid_size_x=n_xy,
            grid_size_y=n_xy,
        )
    else:
        raise ValueError(
            f"Unknown detector_shape '{detector_shape}'. Choose 'disk' or 'rect'."
        )

    theta_re = paraxial.reflection_angle
    prop_axis = np.array([sin(theta_re), 0.0, -cos(theta_re)], dtype=np.float64)

    return DetectorPlacementRecommendation(
        detector_shape=detector_shape,
        detector_parameters=det_params,
        distance_au=float(distance_au),
        distance_m=au_length_to_meters(distance_au),
        distance_lambda0=distance_au / paraxial.wavelength_0,
        distance_rayleighs=distance_au / z_r1,
        aperture_radius_au=float(aperture_radius_au),
        aperture_radius_mm=au_length_to_meters(aperture_radius_au) * 1e3,
        aperture_radius_lambda0=aperture_radius_au / paraxial.wavelength_0,
        reflection_angle_rad=theta_re,
        reflection_angle_deg=float(np.degrees(theta_re)),
        propagation_axis_lab=prop_axis,
        paraxial=paraxial,
        hankel=hankel,
        containment_fraction=float(containment_fraction),
        min_far_field_distance_au=float(min_far_field),
        is_far_field=bool(is_far_field),
        interaction_length_au=float(interaction_length),
        effective_source_radius_au=float(r_source),
    )


def format_detector_placement_report(
    recommendation: DetectorPlacementRecommendation,
) -> str:
    "Formats a human-readable experimental and simulation detector placement report."
    p = recommendation.paraxial
    h = recommendation.hankel
    lambda1_nm = au_length_to_meters(p.wavelength_1) * 1e9
    theta_50_mrad = p.half_angle_for_containment(0.5) * 1e3
    theta_90_mrad = p.half_angle_for_containment(0.9) * 1e3
    theta_99_mrad = p.half_angle_for_containment(0.99) * 1e3
    theta_99_h_mrad = h.half_angle_for_containment(0.99) * 1e3

    if isinstance(recommendation.detector_parameters, DiskDetectorParameters):
        grid_desc = (
            f"Disk (r={recommendation.aperture_radius_mm:.3f} mm, "
            f"Nr={recommendation.detector_parameters.num_radial}, "
            f"Nphi={recommendation.detector_parameters.num_azimuthal}, "
            f"sampling={recommendation.detector_parameters.radial_sampling})"
        )
    else:
        det = recommendation.detector_parameters
        grid_desc = (
            f"Rect ({2.0 * recommendation.aperture_radius_mm:.3f} mm square, "
            f"{det.grid_size_x}x{det.grid_size_y})"
        )

    far_field_status = (
        "FAR-FIELD" if recommendation.is_far_field else "FRESNEL/NEAR-FIELD"
    )
    lines = [
        "Detector Placement & Radiation Scaling Recommendation",
        (
            f"  Beam & Kinematics : LG(p={p.p}, l={p.l}), w0={p.waist_0 / p.wavelength_0:.2f} lambda0, "
            f"gamma={p.gamma:.4f}, a0={p.a_0:.3f} (a_rms={p.a_rms:.3f})"
        ),
        (
            f"  Reflected Carrier : D={p.doppler_factor:.3f}x (D0={p.doppler_factor_linear:.3f}x), "
            f"lambda1={lambda1_nm:.3f} nm, hbar*omega1={p.photon_energy_ev:.2f} eV "
            f"({p.photon_energy_ev / 1e3:.4f} keV)"
        ),
        (
            f"  Reflection Axis   : theta_re={recommendation.reflection_angle_deg:.3f} deg "
            f"({recommendation.reflection_angle_rad:.5f} rad), "
            f"k_re=({recommendation.propagation_axis_lab[0]:.4f}, "
            f"{recommendation.propagation_axis_lab[1]:.4f}, "
            f"{recommendation.propagation_axis_lab[2]:.4f})"
        ),
        (
            f"  Detector Distance : R_det={recommendation.distance_m:.4f} m "
            f"({recommendation.distance_lambda0:.1f} lambda0, {recommendation.distance_rayleighs:.2f} z_R1) "
            f"[{far_field_status}]"
        ),
        (
            f"  Detector Aperture : R_ap={recommendation.aperture_radius_mm:.3f} mm "
            f"({recommendation.aperture_radius_lambda0:.1f} lambda0) for "
            f"{recommendation.containment_fraction * 100:.1f}% containment"
        ),
        (
            f"  Paraxial Cone     : theta_50={theta_50_mrad:.3f} mrad, "
            f"theta_90={theta_90_mrad:.3f} mrad, theta_99={theta_99_mrad:.3f} mrad, "
            f"D4sigma={p.theta_d4sigma * 1e3:.3f} mrad"
        ),
        (
            f"  1D Hankel Cone    : theta_99_Hankel={theta_99_h_mrad:.3f} mrad "
            f"(R_b/w0={h.clipping_ratio:.2f}, max_NL_phase={h.peak_nonlinear_phase_rad:.3f} rad)"
        ),
        (
            f"  Coherent Regime   : w_cross={p.crossover_waist / p.wavelength_0:.3f} lambda0 "
            f"(theta_rel={p.theta_rel * 1e3:.2f} mrad, coherent_narrowed={p.is_coherent_narrowed})"
        ),
        f"  Recommended Grid  : {grid_desc}",
    ]
    report = check_regime_validity(
        recommendation.paraxial,
        bunch_radius=recommendation.hankel.bunch_radius,
        detector_distance=recommendation.distance_au,
        min_rayleighs=recommendation.distance_rayleighs
        if recommendation.is_far_field
        else 12.0,
    )
    if report.has_warnings:
        lines.append(format_regime_warnings(report))
    return "\n".join(lines)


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
    _ = omega  # Retained for consistent diagnostic call signatures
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
    if (
        grid.is_polar
        and centered
        and isinstance(grid.parameters, DiskDetectorParameters)
    ):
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
    """Fits an empirical power law ``y = C * prod_k x_k^{alpha_k}`` in log-log space,
    automatically excluding constant (zero-variance) features so 1D sweeps fit cleanly.
    """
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
    """Fits ``theta(a_0) = theta_0 * (1 + c_a * a_0^2)`` via linear least squares.

    Returns ``(theta_0_fit, c_a, r_squared)``.
    """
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
class RegimeWarning:
    "Single physical or numerical validity warning for a simulation setup."

    code: str
    severity: Literal["warning", "critical"]
    message: str


@dataclass(frozen=True)
class RegimeValidityReport:
    "Dimensionless validity parameters and triggered warnings for a laser-electron setup."

    chi_e: float
    radiation_reaction_loss_fraction: float
    paraxial_epsilon: float
    mirror_braking_ratio: float
    doppler_factor: float
    theta_d4sigma_rad: float
    thin_sheet_alpha: float | None
    longitudinal_phase_mismatch_rad: float
    critical_harmonic_order: int
    warnings: tuple[RegimeWarning, ...]

    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0

    @property
    def has_critical(self) -> bool:
        return any(w.severity == "critical" for w in self.warnings)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(w.code for w in self.warnings)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "chi_e": self.chi_e,
            "radiation_reaction_loss_fraction": self.radiation_reaction_loss_fraction,
            "paraxial_epsilon": self.paraxial_epsilon,
            "mirror_braking_ratio": self.mirror_braking_ratio,
            "doppler_factor": self.doppler_factor,
            "theta_d4sigma_rad": self.theta_d4sigma_rad,
            "thin_sheet_alpha": self.thin_sheet_alpha,
            "longitudinal_phase_mismatch_rad": self.longitudinal_phase_mismatch_rad,
            "critical_harmonic_order": self.critical_harmonic_order,
            "has_warnings": self.has_warnings,
            "has_critical": self.has_critical,
            "warnings": [
                {"code": w.code, "severity": w.severity, "message": w.message}
                for w in self.warnings
            ],
        }


def check_regime_validity(
    paraxial_or_laser: (
        ParaxialScalingResult | GaussianBeamParameters | LaguerreGaussBeamParameters
    ),
    gamma: float | None = None,
    *,
    pulse_parameters: GaussianPulseParameters | None = None,
    incidence_angle: float = 0.0,
    bunch_radius: float | None = None,
    bunch_thickness: float = 0.0,
    num_electrons: int | None = None,
    steps_per_period: int | None = None,
    detector_distance: float | None = None,
    min_rayleighs: float = 12.0,
    a_rms_override: float | None = None,
) -> RegimeValidityReport:
    """Evaluates physical and numerical validity boundaries (quantum QED ``chi_e``,
    classical radiation reaction, mirror reversal, paraxial cone/beam limits,
    RK4 harmonic resolution, collective optical depth, and longitudinal coherence).
    """
    if isinstance(paraxial_or_laser, ParaxialScalingResult):
        paraxial = paraxial_or_laser
    else:
        if gamma is None:
            raise ValueError(
                "gamma must be provided when passing laser_parameters to check_regime_validity"
            )
        paraxial = compute_paraxial_scaling(
            paraxial_or_laser,
            gamma,
            incidence_angle=incidence_angle,
            a_rms_override=a_rms_override,
        )

    g = paraxial.gamma
    beta = paraxial.beta
    cos_in = cos(paraxial.incidence_angle)
    a_rms = paraxial.a_rms
    a_peak = sqrt(2.0) * a_rms
    kappa = g + sqrt(max(g**2 - 1.0, 0.0))

    # Quantum nonlinearity parameter chi_e = gamma * a_peak * (1 + beta*cos(theta_in)) * hbar*omega_0 / (m_e * c^2)
    chi_e = (g * a_peak * (1.0 + beta * cos_in) * paraxial.omega_0) / (m_e * c**2)

    # Pulse energy integral T_g (fallback: 6-cycle cosine-squared pulse)
    t_g = (
        compute_pulse_energy_integral(pulse_parameters)
        if pulse_parameters is not None
        else 0.75 * (6.0 * (2.0 * pi) / paraxial.omega_0)
    )
    # Fractional single-electron Larmor radiative energy loss Delta_gamma / gamma
    rr_loss = (
        (2.0 * (q**2) * (paraxial.omega_0**2))
        / (3.0 * m_e * (c**3))
        * g
        * (1.0 + beta * cos_in)
        * (a_rms**2)
        * t_g
    )

    paraxial_eps = paraxial.wavelength_0 / (2.0 * pi * paraxial.waist_0)
    mirror_braking_ratio = a_rms / kappa
    critical_harmonic = 1 + int(0.5 * (a_rms**3)) if a_rms >= 1.0 else 1

    if bunch_thickness > 0.0:
        k_1 = (2.0 * pi) / paraxial.wavelength_1
        q_z0 = k_1 * (cos_in + cos(paraxial.reflection_angle)) / (1.0 + beta * cos_in)
        long_mismatch = q_z0 * bunch_thickness
    else:
        long_mismatch = 0.0

    alpha: float | None = None
    if num_electrons is not None and bunch_radius is not None and bunch_radius > 0.0:
        refl = compute_thin_sheet_reflectivity(
            num_electrons=num_electrons,
            sheet_radius=bunch_radius,
            gamma=g,
            laser_frequency=paraxial.omega_0,
            incidence_angle=paraxial.incidence_angle,
            doppler_factor=paraxial.doppler_factor,
        )
        alpha = refl.coupling_alpha

    warnings_list: list[RegimeWarning] = []

    if chi_e > 0.05:
        warnings_list.append(
            RegimeWarning(
                code="quantum_qed",
                severity="critical",
                message=(
                    f"Quantum parameter chi_e = {chi_e:.3f} > 0.05 (gamma*a_rms ~ {g * a_rms:.1f}); "
                    "classical electrodynamics breaks down and QED recoil / pair production become important."
                ),
            )
        )

    if rr_loss > 0.01:
        severity: Literal["warning", "critical"] = (
            "critical" if rr_loss > 0.1 else "warning"
        )
        warnings_list.append(
            RegimeWarning(
                code="radiation_reaction",
                severity=severity,
                message=(
                    f"Estimated classical radiation reaction loss Delta_gamma/gamma = {rr_loss * 100:.2f}% > 1%; "
                    "test-particle Lorentz trajectories neglect radiative damping."
                ),
            )
        )

    if paraxial.doppler_factor <= 1.0:
        warnings_list.append(
            RegimeWarning(
                code="mirror_reversal",
                severity="critical",
                message=(
                    f"Ponderomotive mirror reversal: a_rms = {a_rms:.2f} >= gamma+sqrt(gamma^2-1) = {kappa:.2f} "
                    f"(Doppler D = {paraxial.doppler_factor:.3f} <= 1). Laser snowplows electrons forward; "
                    "flying-mirror reflection and paraxial cone scaling are invalid here."
                ),
            )
        )
    elif mirror_braking_ratio >= 0.5 or paraxial.a_0 >= 1.0:
        warnings_list.append(
            RegimeWarning(
                code="nonlinear_harmonics",
                severity="warning",
                message=(
                    f"Strongly nonlinear regime (a_0 = {paraxial.a_0:.2f}, a_rms = {a_rms:.2f}, "
                    f"a_rms/kappa = {mirror_braking_ratio:.2f}, harmonic order n_crit ~ {critical_harmonic}); "
                    "linear paraxial cone formulas underpredict divergence, and single-frequency / 1D Hankel "
                    "models omit power transferred into higher nonlinear Thomson harmonics and transverse drift."
                ),
            )
        )

    if paraxial_eps > 1.0 / (2.0 * pi * 3.0):
        warnings_list.append(
            RegimeWarning(
                code="nonparaxial_focus",
                severity="warning",
                message=(
                    f"Tight focus w_0/lambda_0 = {paraxial.waist_0 / paraxial.wavelength_0:.2f} < 3.0 "
                    f"(epsilon = {paraxial_eps:.3f}); O(epsilon^2) non-paraxial incident-beam corrections are omitted."
                ),
            )
        )

    if paraxial.doppler_factor > 1.0 and not paraxial.is_paraxial_valid:
        warnings_list.append(
            RegimeWarning(
                code="nonparaxial_cone",
                severity="warning",
                message=(
                    f"Reflected cone exceeds small-angle paraxial regime (theta_D4sigma = {paraxial.theta_d4sigma:.3f} rad, "
                    f"lambda_1/w_0 = {paraxial.wavelength_1 / paraxial.waist_0:.3f}); tan(theta) vs. theta and "
                    "hemispherical aperture saturation affect moment-based cone widths."
                ),
            )
        )

    if steps_per_period is not None:
        required_steps = max(40, 20 * min(critical_harmonic, 50))
        if steps_per_period < required_steps:
            warnings_list.append(
                RegimeWarning(
                    code="rk4_timestep",
                    severity="warning",
                    message=(
                        f"steps_per_period = {steps_per_period} may under-resolve relativistic harmonics "
                        f"(n_crit ~ {critical_harmonic}; recommend >= {required_steps} steps/T_0)."
                    ),
                )
            )

    if long_mismatch > pi:
        warnings_list.append(
            RegimeWarning(
                code="longitudinal_dephasing",
                severity="warning",
                message=(
                    f"Longitudinal bunch thickness phase mismatch q_z*L_z = {long_mismatch:.2f} rad > pi "
                    f"(L_z/lambda_1 = {bunch_thickness / paraxial.wavelength_1:.2f}); coherent N_e^2 gain is suppressed "
                    "and macro-particle 1/N_sim shot noise can mask the physical coherent signal."
                ),
            )
        )

    if alpha is not None and (alpha**2) > 0.1:
        warnings_list.append(
            RegimeWarning(
                code="collective_screening",
                severity="critical",
                message=(
                    f"High sheet optical depth alpha = {alpha:.3f} (alpha^2 = {alpha**2:.3f} > 0.1); "
                    "collective reflected self-fields / plasma screening break the test-particle approximation."
                ),
            )
        )

    if (
        detector_distance is not None
        and detector_distance < min_rayleighs * paraxial.rayleigh_range_1 * 0.99
    ):
        warnings_list.append(
            RegimeWarning(
                code="near_field_detector",
                severity="warning",
                message=(
                    f"Detector distance {detector_distance / paraxial.rayleigh_range_1:.2f} z_R1 "
                    f"< {min_rayleighs:.1f} z_R1 lies in the Fresnel / near-field zone."
                ),
            )
        )

    return RegimeValidityReport(
        chi_e=float(chi_e),
        radiation_reaction_loss_fraction=float(rr_loss),
        paraxial_epsilon=float(paraxial_eps),
        mirror_braking_ratio=float(mirror_braking_ratio),
        doppler_factor=float(paraxial.doppler_factor),
        theta_d4sigma_rad=float(paraxial.theta_d4sigma),
        thin_sheet_alpha=float(alpha) if alpha is not None else None,
        longitudinal_phase_mismatch_rad=float(long_mismatch),
        critical_harmonic_order=int(critical_harmonic),
        warnings=tuple(warnings_list),
    )


def format_regime_warnings(report: RegimeValidityReport) -> str:
    "Formats triggered physical/numerical validity warnings into a multi-line string."
    if not report.has_warnings:
        return "Regime validity: all physical and numerical checks passed."
    lines = ["Regime Validity Warnings:"]
    for warn in report.warnings:
        tag = "CRITICAL" if warn.severity == "critical" else "WARNING"
        lines.append(f"  [{tag}:{warn.code}] {warn.message}")
    return "\n".join(lines)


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
    laser_parameters: GaussianBeamParameters | LaguerreGaussBeamParameters,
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
    ``radial_spectrum.npz`` with dressed ``omega_1`` and ``theta_* = 2 / (k_{1,ref} w_0)``.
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

    radial_line = build_radial_detector_line(
        max_radius=max_radius,
        distance=detector_distance,
        num_angles=num_angles,
        reflection_angle=reflection_angle,
        azimuth_rad=radians(azimuth_deg),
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


def compute_lg_ring_peaks_and_nulls(
    beam_radius: float,
    p: int = 0,
    l: int = 0,
    *,
    is_lg: bool = True,
    max_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the exact radial intensity peak radii and null radii for a Gaussian
    or Laguerre-Gauss mode with beam radius ``w(z) = beam_radius``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(ring_peak_radii, null_radii)`` sorted in ascending order. For ``is_lg=True``,
        there are ``p + 1`` ring peaks and ``p + int(l != 0)`` exact nulls (including
        the on-axis vortex null ``r = 0`` when ``l != 0``).
    """
    if beam_radius <= 0.0:
        raise ValueError(f"beam_radius must be positive, got {beam_radius}")
    if p < 0:
        raise ValueError(f"radial index p must be >= 0, got {p}")

    if not is_lg:
        peaks = np.array([0.0], dtype=np.float64)
        nulls = np.zeros((0,), dtype=np.float64)
        if max_radius is not None:
            peaks = peaks[peaks <= max_radius]
        return peaks, nulls

    abs_l = abs(l)
    null_xis: list[float] = []
    if abs_l > 0:
        null_xis.append(0.0)

    roots_arr = np.zeros((0,), dtype=np.float64)
    if p > 0:
        roots_raw, _ = roots_genlaguerre(p, abs_l)
        roots_arr = np.asarray(roots_raw, dtype=np.float64)
        null_xis.extend(roots_arr.tolist())

    null_radii = beam_radius * np.sqrt(np.asarray(null_xis, dtype=np.float64) / 2.0)

    if p == 0 and abs_l == 0:
        peak_radii = np.array([0.0], dtype=np.float64)
    elif p == 0:
        peak_radii = np.array([beam_radius * sqrt(abs_l / 2.0)], dtype=np.float64)
    else:
        norm_sq = 2.0 * factorial(p) / factorial(p + abs_l)

        def neg_intensity(xi_val: float) -> float:
            if xi_val < 0.0:
                return 0.0
            v = (xi_val**abs_l) if abs_l > 0 else 1.0
            lag = float(eval_genlaguerre(p, abs_l, xi_val))
            return -(norm_sq * v * exp(-xi_val) * (lag**2))

        xi_upper = max(
            float(roots_arr[-1]) + 2.0 * (abs_l + 6.0),
            4.0 * (2 * p + abs_l + 2),
        )
        peak_xis: list[float] = []
        if abs_l == 0:
            peak_xis.append(0.0)
            edges = [*roots_arr.tolist(), xi_upper]
        else:
            edges = [0.0, *roots_arr.tolist(), xi_upper]

        for idx in range(len(edges) - 1):
            res = minimize_scalar(
                neg_intensity,
                bounds=(float(edges[idx]), float(edges[idx + 1])),
                method="bounded",
                options={"xatol": 1e-12},
            )
            peak_xis.append(float(res.x))

        peak_radii = beam_radius * np.sqrt(np.asarray(peak_xis, dtype=np.float64) / 2.0)

    if max_radius is not None:
        peak_radii = peak_radii[peak_radii <= max_radius]
        null_radii = null_radii[null_radii <= max_radius]

    return peak_radii, null_radii


@dataclass(frozen=True)
class RingOccupancy:
    """Annular breakdown of electrons and beam power for one LG radial ring clipped to the disk."""

    ring_index: int
    r_min: float
    r_max: float
    r_peak: float
    peak_in_disk: bool
    peak_intensity_rel: float
    electron_fraction: float
    exact_area_fraction: float
    beam_power_fraction: float
    mean_intensity_rel: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring_index": self.ring_index,
            "r_min_au": self.r_min,
            "r_max_au": self.r_max,
            "r_peak_au": self.r_peak,
            "peak_in_disk": self.peak_in_disk,
            "peak_intensity_rel": self.peak_intensity_rel,
            "electron_fraction": self.electron_fraction,
            "exact_area_fraction": self.exact_area_fraction,
            "beam_power_fraction": self.beam_power_fraction,
            "mean_intensity_rel": self.mean_intensity_rel,
        }


@dataclass(frozen=True)
class DiskIntensityAnalysis:
    """Complete numerical and spatial characterization of the laser intensity felt by
    electrons uniformly distributed across a flat disk perpendicular to the optical axis.
    """

    is_lg: bool
    radial_index: int
    azimuthal_index: int
    wavelength: float
    waist_radius: float
    rayleigh_range: float
    z_position: float
    beam_radius_at_z: float
    disk_radius: float
    a_0: float
    sampling_method: str
    num_electrons: int
    seed: int

    peak_intensity_norm_i0: float
    focus_peak_intensity_norm_i0: float
    peak_intensity_au: float
    peak_intensity_w_cm2: float
    peak_a_rms: float
    interception_fraction: float

    ring_peak_radii: np.ndarray
    ring_peak_intensities_rel: np.ndarray
    null_radii: np.ndarray
    ring_breakdown: tuple[RingOccupancy, ...]

    electron_positions_3d: np.ndarray
    electron_radii: np.ndarray
    electron_intensity_rel: np.ndarray
    electron_intensity_norm_i0: np.ndarray
    electron_intensity_w_cm2: np.ndarray
    electron_a_rms: np.ndarray

    mean_rel: float
    std_rel: float
    cv_rel: float
    skewness_rel: float
    min_rel: float
    max_rel: float
    percentiles_rel: dict[str, float]
    mean_w_cm2: float
    mean_a_rms: float
    rms_a_eff: float

    exact_mean_rel: float
    exact_std_rel: float
    exact_median_rel: float
    exact_percentiles_rel: dict[str, float]
    effective_area_fraction: float

    frac_below_001: float
    frac_below_005: float
    frac_below_010: float
    frac_mid_010_050: float
    frac_above_050: float
    frac_above_080: float

    exact_frac_below_001: float
    exact_frac_below_005: float
    exact_frac_below_010: float
    exact_frac_mid_010_050: float
    exact_frac_above_050: float
    exact_frac_above_080: float

    radial_profile_r: np.ndarray
    radial_profile_intensity_rel: np.ndarray
    radial_profile_a_rms: np.ndarray
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_intensity_rel: np.ndarray
    continuum_quad_intensity_rel: np.ndarray
    continuum_quad_a_rms: np.ndarray
    continuum_cdf_intensity_rel: np.ndarray
    continuum_cdf_prob: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "beam_type": "laguerre-gauss" if self.is_lg else "gaussian",
            "radial_index": self.radial_index,
            "azimuthal_index": self.azimuthal_index,
            "wavelength_au": self.wavelength,
            "waist_radius_au": self.waist_radius,
            "waist_radius_lambda": self.waist_radius / self.wavelength,
            "rayleigh_range_au": self.rayleigh_range,
            "z_position_au": self.z_position,
            "z_position_zr": self.z_position / self.rayleigh_range,
            "beam_radius_at_z_au": self.beam_radius_at_z,
            "beam_radius_at_z_w0": self.beam_radius_at_z / self.waist_radius,
            "disk_radius_au": self.disk_radius,
            "disk_radius_lambda": self.disk_radius / self.wavelength,
            "disk_radius_w0": self.disk_radius / self.waist_radius,
            "disk_radius_wz": self.disk_radius / self.beam_radius_at_z,
            "a_0": self.a_0,
            "sampling_method": self.sampling_method,
            "num_electrons": self.num_electrons,
            "seed": self.seed,
            "peak_intensity_norm_i0": self.peak_intensity_norm_i0,
            "focus_peak_intensity_norm_i0": self.focus_peak_intensity_norm_i0,
            "peak_intensity_au": self.peak_intensity_au,
            "peak_intensity_w_cm2": self.peak_intensity_w_cm2,
            "peak_a_rms": self.peak_a_rms,
            "interception_fraction": self.interception_fraction,
            "ring_peak_radii_w0": (self.ring_peak_radii / self.waist_radius).tolist(),
            "ring_peak_intensities_rel": self.ring_peak_intensities_rel.tolist(),
            "null_radii_w0": (self.null_radii / self.waist_radius).tolist(),
            "ring_breakdown": [ring.to_dict() for ring in self.ring_breakdown],
            "sampled_stats": {
                "mean_rel": self.mean_rel,
                "std_rel": self.std_rel,
                "cv_rel": self.cv_rel,
                "skewness_rel": self.skewness_rel,
                "min_rel": self.min_rel,
                "max_rel": self.max_rel,
                "percentiles_rel": self.percentiles_rel,
                "mean_w_cm2": self.mean_w_cm2,
                "mean_a_rms": self.mean_a_rms,
                "rms_a_eff": self.rms_a_eff,
                "frac_below_001": self.frac_below_001,
                "frac_below_005": self.frac_below_005,
                "frac_below_010": self.frac_below_010,
                "frac_mid_010_050": self.frac_mid_010_050,
                "frac_above_050": self.frac_above_050,
                "frac_above_080": self.frac_above_080,
            },
            "exact_continuum_stats": {
                "mean_rel": self.exact_mean_rel,
                "std_rel": self.exact_std_rel,
                "median_rel": self.exact_median_rel,
                "percentiles_rel": self.exact_percentiles_rel,
                "effective_area_fraction": self.effective_area_fraction,
                "frac_below_001": self.exact_frac_below_001,
                "frac_below_005": self.exact_frac_below_005,
                "frac_below_010": self.exact_frac_below_010,
                "frac_mid_010_050": self.exact_frac_mid_010_050,
                "frac_above_050": self.exact_frac_above_050,
                "frac_above_080": self.exact_frac_above_080,
            },
        }


def _compute_occupancy_fractions(
    values_rel: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    n = len(values_rel)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    below_001 = float(np.mean(values_rel < 0.01))
    below_005 = float(np.mean(values_rel < 0.05))
    below_010 = float(np.mean(values_rel < 0.10))
    mid_010_050 = float(np.mean((values_rel >= 0.10) & (values_rel < 0.50)))
    above_050 = float(np.mean(values_rel >= 0.50))
    above_080 = float(np.mean(values_rel >= 0.80))
    return below_001, below_005, below_010, mid_010_050, above_050, above_080


def _compute_percentiles_dict(values_rel: np.ndarray) -> dict[str, float]:
    levels = (10, 25, 50, 75, 90, 95, 99)
    vals = np.percentile(values_rel, levels)
    return {f"p{lvl}": float(val) for lvl, val in zip(levels, vals, strict=True)}


def analyze_disk_effective_intensity(
    laser_parameters: GaussianBeamParameters | LaguerreGaussBeamParameters,
    *,
    disk_radius: float,
    a_0: float,
    num_electrons: int = 50_000,
    z_position: float = 0.0,
    sampling_method: str = "random",
    seed: int = 42,
    grid_size: int = 256,
    num_continuum_nodes: int = 100_000,
) -> DiskIntensityAnalysis:
    """Analyzes the spatial beam profile and the distribution of effective laser
    intensities experienced by electrons uniformly distributed on a flat disk
    perpendicular to the optical axis at ``z = z_position``.
    """
    if disk_radius <= 0.0:
        raise ValueError(f"disk_radius must be positive, got {disk_radius}")
    if num_electrons <= 0:
        raise ValueError(f"num_electrons must be positive, got {num_electrons}")
    if a_0 < 0.0:
        raise ValueError(f"a_0 must be non-negative, got {a_0}")
    if grid_size < 16:
        raise ValueError(f"grid_size must be >= 16, got {grid_size}")
    if num_continuum_nodes < 100:
        raise ValueError(
            f"num_continuum_nodes must be >= 100, got {num_continuum_nodes}"
        )

    is_lg = isinstance(laser_parameters, LaguerreGaussBeamParameters)
    p = laser_parameters.radial_index if is_lg else 0
    l = laser_parameters.azimuthal_index if is_lg else 0

    w_0 = laser_parameters.waist_radius
    wavelength = laser_parameters.wavelength
    z_R = (pi * (w_0**2)) / wavelength
    w_z = w_0 * sqrt(1.0 + (z_position / z_R) ** 2)

    ring_peak_radii, null_radii = compute_lg_ring_peaks_and_nulls(
        w_z, p=p, l=l, is_lg=is_lg
    )
    zeros = np.zeros_like(ring_peak_radii)
    ring_peak_i0 = compute_beam_transverse_intensity_normalized(
        laser_parameters, ring_peak_radii, zeros, z_position
    )
    peak_intensity_norm_i0 = float(np.max(ring_peak_i0))
    if peak_intensity_norm_i0 <= 0.0:
        raise RuntimeError("Computed beam peak intensity must be positive.")

    ring_peak_radii_focus, _ = compute_lg_ring_peaks_and_nulls(
        w_0, p=p, l=l, is_lg=is_lg
    )
    focus_peak_i0 = compute_beam_transverse_intensity_normalized(
        laser_parameters,
        ring_peak_radii_focus,
        np.zeros_like(ring_peak_radii_focus),
        0.0,
    )
    focus_peak_intensity_norm_i0 = float(np.max(focus_peak_i0))

    ring_peak_intensities_rel = ring_peak_i0 / peak_intensity_norm_i0
    E_0 = laser_parameters.amplitude
    i0_au = (c / (8.0 * pi)) * (E_0**2)
    peak_intensity_au = i0_au * peak_intensity_norm_i0
    peak_intensity_w_cm2 = peak_intensity_au * AU_INTENSITY_TO_W_CM2
    peak_a_rms = abs(a_0) * sqrt(0.5 * peak_intensity_norm_i0)

    interception_fraction = compute_incident_beam_interception_fraction(
        laser_parameters, disk_radius, z_plane=z_position
    )

    generator = np.random.default_rng(seed)
    positions_3d = generate_initial_positions_on_thin_sheet(
        disk_radius=disk_radius,
        num_particles=num_electrons,
        z_center=z_position,
        thickness=0.0,
        sampling_method=sampling_method,
        generator=generator,
    )
    electron_radii = np.hypot(positions_3d[:, 0], positions_3d[:, 1])
    electron_intensity_norm_i0 = compute_beam_transverse_intensity_normalized(
        laser_parameters, positions_3d[:, 0], positions_3d[:, 1], positions_3d[:, 2]
    )
    electron_intensity_rel = electron_intensity_norm_i0 / peak_intensity_norm_i0
    electron_intensity_w_cm2 = (
        i0_au * electron_intensity_norm_i0 * AU_INTENSITY_TO_W_CM2
    )
    electron_a_rms = abs(a_0) * np.sqrt(0.5 * electron_intensity_norm_i0)

    # Exact continuum radial quadrature (equal-area nodes r_k = R * sqrt((k + 0.5)/N))
    quad_idx = np.arange(num_continuum_nodes, dtype=np.float64)
    quad_r = disk_radius * np.sqrt((quad_idx + 0.5) / num_continuum_nodes)
    quad_i0 = compute_beam_transverse_intensity_normalized(
        laser_parameters, quad_r, np.zeros_like(quad_r), z_position
    )
    continuum_quad_intensity_rel = quad_i0 / peak_intensity_norm_i0
    continuum_quad_a_rms = abs(a_0) * np.sqrt(0.5 * quad_i0)

    sorted_quad = np.sort(continuum_quad_intensity_rel)
    cdf_indices = np.linspace(0, num_continuum_nodes - 1, 512, dtype=int)
    continuum_cdf_intensity_rel = sorted_quad[cdf_indices]
    continuum_cdf_prob = (cdf_indices + 0.5) / num_continuum_nodes

    # Per-ring breakdown partitioned by radial roots of L_p^{|l|}
    interior_nulls = (
        null_radii[1:] if (is_lg and abs(l) > 0) else null_radii
    )
    zone_edges = [0.0, *interior_nulls.tolist(), inf]
    total_transverse_norm = pi * (w_0**2) if is_lg else 0.5 * pi * (w_0**2)

    ring_breakdown_list: list[RingOccupancy] = []
    num_zones = len(ring_peak_radii)
    for idx in range(num_zones):
        r_lo = min(zone_edges[idx], disk_radius)
        r_hi = min(zone_edges[idx + 1], disk_radius)
        r_peak = float(ring_peak_radii[idx])
        peak_in_disk = r_peak <= disk_radius
        peak_rel = float(ring_peak_intensities_rel[idx])

        if r_hi <= r_lo:
            ring_breakdown_list.append(
                RingOccupancy(
                    ring_index=idx + 1,
                    r_min=r_lo,
                    r_max=r_hi,
                    r_peak=r_peak,
                    peak_in_disk=False,
                    peak_intensity_rel=peak_rel,
                    electron_fraction=0.0,
                    exact_area_fraction=0.0,
                    beam_power_fraction=0.0,
                    mean_intensity_rel=0.0,
                )
            )
            continue

        is_last_clipped = r_hi >= disk_radius - 1e-12 * disk_radius
        if is_last_clipped:
            mask = (electron_radii >= r_lo) & (electron_radii <= r_hi + 1e-12)
        else:
            mask = (electron_radii >= r_lo) & (electron_radii < r_hi)
        electron_fraction = float(np.mean(mask))
        exact_area_fraction = float((r_hi**2 - r_lo**2) / (disk_radius**2))

        # Exact Gauss-Legendre quadrature over annulus [r_lo, r_hi]
        n_gl = max(48, 2 * p + abs(l) + 32)
        t_gl, w_gl = np.polynomial.legendre.leggauss(n_gl)
        r_sq_lo = r_lo**2
        r_sq_hi = r_hi**2
        r_sq_nodes = 0.5 * (r_sq_hi - r_sq_lo) * t_gl + 0.5 * (r_sq_hi + r_sq_lo)
        r_nodes = np.sqrt(r_sq_nodes)
        w_area = pi * 0.5 * (r_sq_hi - r_sq_lo) * w_gl
        u_sq_nodes = compute_beam_transverse_intensity_normalized(
            laser_parameters, r_nodes, np.zeros_like(r_nodes), z_position
        )
        annulus_power = float(np.sum(u_sq_nodes * w_area))
        beam_power_fraction = annulus_power / total_transverse_norm
        mean_intensity_rel = float(
            (annulus_power / (pi * (r_sq_hi - r_sq_lo))) / peak_intensity_norm_i0
        )

        ring_breakdown_list.append(
            RingOccupancy(
                ring_index=idx + 1,
                r_min=r_lo,
                r_max=r_hi,
                r_peak=r_peak,
                peak_in_disk=peak_in_disk,
                peak_intensity_rel=peak_rel,
                electron_fraction=electron_fraction,
                exact_area_fraction=exact_area_fraction,
                beam_power_fraction=beam_power_fraction,
                mean_intensity_rel=mean_intensity_rel,
            )
        )

    mean_rel = float(np.mean(electron_intensity_rel))
    std_rel = float(np.std(electron_intensity_rel))
    cv_rel = std_rel / mean_rel if mean_rel > 0.0 else 0.0
    if std_rel > 0.0:
        centered = (electron_intensity_rel - mean_rel) / std_rel
        skewness_rel = float(np.mean(centered**3))
    else:
        skewness_rel = 0.0

    exact_mean_rel = float(np.mean(continuum_quad_intensity_rel))
    exact_std_rel = float(np.std(continuum_quad_intensity_rel))
    exact_sq_mean = float(np.mean(np.square(continuum_quad_intensity_rel)))
    effective_area_fraction = (
        (exact_mean_rel**2) / exact_sq_mean if exact_sq_mean > 0.0 else 0.0
    )

    exact_percentiles = _compute_percentiles_dict(continuum_quad_intensity_rel)

    sampled_occ = _compute_occupancy_fractions(electron_intensity_rel)
    exact_occ = _compute_occupancy_fractions(continuum_quad_intensity_rel)

    # Spatial 1D radial & 2D beam grids covering disk and main beam extent
    max_ring_r = float(ring_peak_radii[-1]) if len(ring_peak_radii) > 0 else w_z
    plot_half_span = max(1.2 * disk_radius, 1.35 * max_ring_r, 2.5 * w_z)
    radial_profile_r = np.linspace(0.0, plot_half_span, 1024, dtype=np.float64)
    rad_i0 = compute_beam_transverse_intensity_normalized(
        laser_parameters,
        radial_profile_r,
        np.zeros_like(radial_profile_r),
        z_position,
    )
    radial_profile_intensity_rel = rad_i0 / peak_intensity_norm_i0
    radial_profile_a_rms = abs(a_0) * np.sqrt(0.5 * rad_i0)

    axis_coords = np.linspace(-plot_half_span, plot_half_span, grid_size, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(axis_coords, axis_coords, indexing="ij")
    grid_i0 = compute_beam_transverse_intensity_normalized(
        laser_parameters, grid_x, grid_y, z_position
    )
    grid_intensity_rel = grid_i0 / peak_intensity_norm_i0

    return DiskIntensityAnalysis(
        is_lg=is_lg,
        radial_index=p,
        azimuthal_index=l,
        wavelength=wavelength,
        waist_radius=w_0,
        rayleigh_range=z_R,
        z_position=z_position,
        beam_radius_at_z=w_z,
        disk_radius=disk_radius,
        a_0=a_0,
        sampling_method=sampling_method,
        num_electrons=num_electrons,
        seed=seed,
        peak_intensity_norm_i0=peak_intensity_norm_i0,
        focus_peak_intensity_norm_i0=focus_peak_intensity_norm_i0,
        peak_intensity_au=peak_intensity_au,
        peak_intensity_w_cm2=peak_intensity_w_cm2,
        peak_a_rms=peak_a_rms,
        interception_fraction=interception_fraction,
        ring_peak_radii=ring_peak_radii,
        ring_peak_intensities_rel=ring_peak_intensities_rel,
        null_radii=null_radii,
        ring_breakdown=tuple(ring_breakdown_list),
        electron_positions_3d=positions_3d,
        electron_radii=electron_radii,
        electron_intensity_rel=electron_intensity_rel,
        electron_intensity_norm_i0=electron_intensity_norm_i0,
        electron_intensity_w_cm2=electron_intensity_w_cm2,
        electron_a_rms=electron_a_rms,
        mean_rel=mean_rel,
        std_rel=std_rel,
        cv_rel=cv_rel,
        skewness_rel=skewness_rel,
        min_rel=float(np.min(electron_intensity_rel)),
        max_rel=float(np.max(electron_intensity_rel)),
        percentiles_rel=_compute_percentiles_dict(electron_intensity_rel),
        mean_w_cm2=float(np.mean(electron_intensity_w_cm2)),
        mean_a_rms=float(np.mean(electron_a_rms)),
        rms_a_eff=float(np.sqrt(np.mean(np.square(electron_a_rms)))),
        exact_mean_rel=exact_mean_rel,
        exact_std_rel=exact_std_rel,
        exact_median_rel=exact_percentiles["p50"],
        exact_percentiles_rel=exact_percentiles,
        effective_area_fraction=effective_area_fraction,
        frac_below_001=sampled_occ[0],
        frac_below_005=sampled_occ[1],
        frac_below_010=sampled_occ[2],
        frac_mid_010_050=sampled_occ[3],
        frac_above_050=sampled_occ[4],
        frac_above_080=sampled_occ[5],
        exact_frac_below_001=exact_occ[0],
        exact_frac_below_005=exact_occ[1],
        exact_frac_below_010=exact_occ[2],
        exact_frac_mid_010_050=exact_occ[3],
        exact_frac_above_050=exact_occ[4],
        exact_frac_above_080=exact_occ[5],
        radial_profile_r=radial_profile_r,
        radial_profile_intensity_rel=radial_profile_intensity_rel,
        radial_profile_a_rms=radial_profile_a_rms,
        grid_x=grid_x,
        grid_y=grid_y,
        grid_intensity_rel=grid_intensity_rel,
        continuum_quad_intensity_rel=continuum_quad_intensity_rel,
        continuum_quad_a_rms=continuum_quad_a_rms,
        continuum_cdf_intensity_rel=continuum_cdf_intensity_rel,
        continuum_cdf_prob=continuum_cdf_prob,
    )


def format_disk_intensity_report(analysis: DiskIntensityAnalysis) -> str:
    """Formats a clear numerical summary report for ``DiskIntensityAnalysis``."""
    mode_label = (
        f"LG(p={analysis.radial_index}, l={analysis.azimuthal_index})"
        if analysis.is_lg
        else "Gaussian"
    )
    w_0 = analysis.waist_radius
    lam = analysis.wavelength
    lines = [
        f"=== Effective Laser Intensity on Uniform Flat Disk ({mode_label}) ===",
        (
            f"Beam: w_0 = {w_0 / lam:.2f} lambda_0 ({au_length_to_meters(w_0) * 1e6:.2f} um), "
            f"z = {analysis.z_position / analysis.rayleigh_range:.3f} z_R "
            f"(w(z) = {analysis.beam_radius_at_z / w_0:.3f} w_0)"
        ),
        (
            f"Disk: R_disk = {analysis.disk_radius / w_0:.3f} w_0 "
            f"({analysis.disk_radius / lam:.2f} lambda_0), "
            f"N_e = {analysis.num_electrons:,} ({analysis.sampling_method}), "
            f"intercepted beam power = {analysis.interception_fraction * 100.0:.2f}%"
        ),
        (
            f"Peak scale: a_0 = {analysis.a_0:.4g}, "
            f"I_max = {analysis.peak_intensity_w_cm2:.4e} W/cm^2 "
            f"({analysis.peak_intensity_norm_i0:.4f} I_0), "
            f"a_rms,max = {analysis.peak_a_rms:.4f}"
        ),
        "",
        "Radial structure in disk plane:",
        "  Null radii (r/w_0): "
        + (
            ", ".join(f"{r / w_0:.4f}" for r in analysis.null_radii)
            if len(analysis.null_radii) > 0
            else "none"
        ),
        "  Ring peaks (r/w_0 -> I/I_max): "
        + ", ".join(
            f"{r / w_0:.4f} ({val * 100.0:.1f}%)"
            for r, val in zip(
                analysis.ring_peak_radii, analysis.ring_peak_intensities_rel, strict=True
            )
        ),
        "",
        "Per-ring annular breakdown (clipped to disk R_disk):",
        "  Ring | r/w_0 range     | Peak I/I_max | Electrons | Beam Power | Mean I/I_max",
    ]
    for ring in analysis.ring_breakdown:
        peak_tag = "*" if not ring.peak_in_disk else " "
        lines.append(
            f"  #{ring.ring_index:<3d} | "
            f"[{ring.r_min / w_0:5.3f}, {ring.r_max / w_0:5.3f}] | "
            f"{ring.peak_intensity_rel * 100.0:10.2f}%{peak_tag} | "
            f"{ring.electron_fraction * 100.0:8.2f}% | "
            f"{ring.beam_power_fraction * 100.0:9.2f}% | "
            f"{ring.mean_intensity_rel * 100.0:10.2f}%"
        )

    lines.extend(
        [
            "",
            "Felt intensity distribution (I / I_max) across disk electrons (sampled | exact continuum):",
            (
                f"  Mean   : {analysis.mean_rel:.4f} ({analysis.mean_w_cm2:.3e} W/cm^2) | "
                f"{analysis.exact_mean_rel:.4f}"
            ),
            f"  Std    : {analysis.std_rel:.4f} (CV = {analysis.cv_rel:.3f}) | {analysis.exact_std_rel:.4f}",
            f"  Median : {analysis.percentiles_rel['p50']:.4f} | {analysis.exact_median_rel:.4f}",
            f"  Min/Max: {analysis.min_rel:.4e} / {analysis.max_rel:.4f}",
            (
                f"  a_rms  : mean = {analysis.mean_a_rms:.4f}, "
                f"RMS sqrt(<a_rms^2>) = {analysis.rms_a_eff:.4f} "
                f"(vs peak {analysis.peak_a_rms:.4f})"
            ),
            (
                f"  Effective area ratio <I>^2 / <I^2>: {analysis.effective_area_fraction:.4f}"
            ),
            (
                "  Quantiles (p10 / p25 / p50 / p75 / p90 / p95 / p99): "
                + " / ".join(
                    f"{analysis.percentiles_rel[k]:.3f}"
                    for k in ("p10", "p25", "p50", "p75", "p90", "p95", "p99")
                )
            ),
            "",
            "Valley vs. ring-peak occupancy (sampled | exact continuum):",
            f"  Deep nulls (I/I_max < 1%)   : {analysis.frac_below_001 * 100.0:6.2f}% | {analysis.exact_frac_below_001 * 100.0:6.2f}%",
            f"  Valleys    (I/I_max < 5%)   : {analysis.frac_below_005 * 100.0:6.2f}% | {analysis.exact_frac_below_005 * 100.0:6.2f}%",
            f"  Low field  (I/I_max < 10%)  : {analysis.frac_below_010 * 100.0:6.2f}% | {analysis.exact_frac_below_010 * 100.0:6.2f}%",
            f"  Mid slope  (10% <= I < 50%) : {analysis.frac_mid_010_050 * 100.0:6.2f}% | {analysis.exact_frac_mid_010_050 * 100.0:6.2f}%",
            f"  Bright     (I/I_max >= 50%) : {analysis.frac_above_050 * 100.0:6.2f}% | {analysis.exact_frac_above_050 * 100.0:6.2f}%",
            f"  Near peaks (I/I_max >= 80%) : {analysis.frac_above_080 * 100.0:6.2f}% | {analysis.exact_frac_above_080 * 100.0:6.2f}%",
        ]
    )
    return "\n".join(lines)
