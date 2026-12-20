from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, hypot, inf, isclose, pi, sqrt
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from scipy.special import eval_genlaguerre, gammaln

from electrodynamics.analysis.angular_momentum import (
    compute_detector_oam_spectral_density,
    compute_oam_per_photon,
)
from electrodynamics.analysis.scaling import (
    ParaxialScalingResult,
    compute_paraxial_scaling,
)
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.detectors.geometries import DiskDetector, RectDetector
from electrodynamics.detectors.grid import DetectorGrid
from electrodynamics.detectors.placement import FixedPlacement
from electrodynamics.engine.observables import Detector2D
from electrodynamics.io.run_store import RunStore
from electrodynamics.io.serialization import from_json_compatible
from electrodynamics.optics.beams import GaussianBeam, LaguerreGaussBeam

type PhaseReference = Literal["spherical-subtracted", "planar"]
type ProjectionMethod = Literal["projection", "least-squares"]
type FitMethod = Literal["optimize", "moments", "analytical"]
type FitObjective = Literal["m2", "target-purity"]


def _json_safe_float(value: float) -> float | None:
    val = float(value)
    return None if not np.isfinite(val) else val


def _wrap_angle(angle: float) -> float:
    return float((angle + pi) % (2.0 * pi) - pi)


def _extract_electric_field_2d(
    grid: DetectorGrid, electric_field: np.ndarray
) -> np.ndarray:
    arr = np.asarray(electric_field, dtype=np.complex128)
    arr_2d = grid.reshape_to_grid(arr) if arr.ndim == 2 else arr
    expected = (*grid.grid_shape, 3)
    if arr_2d.shape != expected:
        raise ValueError(
            f"electric_field shape {arr_2d.shape} does not match detector grid shape {expected}"
        )
    return arr_2d


def _resolve_detector_distance(grid: DetectorGrid, distance: float | None) -> float:
    if distance is not None:
        dist = abs(float(distance))
        if dist <= 0.0:
            raise ValueError(f"detector distance must be positive, got {distance}")
        return dist
    dist = float(np.mean(np.abs(grid.local_coords_2d[..., 2])))
    if dist <= 0.0:
        raise ValueError(
            f"detector distance inferred from grid must be positive, got {dist}"
        )
    return dist


def _is_centered_uniform_polar(
    grid: DetectorGrid, center_x: float, center_y: float
) -> bool:
    if not grid.is_polar:
        return False
    extent = max(1.0, float(grid.parameters.transverse_extent()))
    if abs(center_x) > 1e-12 * extent or abs(center_y) > 1e-12 * extent:
        return False
    x = grid.local_coords_2d[..., 0]
    y = grid.local_coords_2d[..., 1]
    r = np.hypot(x, y)
    if not np.allclose(r[:, :1], r, rtol=1e-10, atol=1e-12 * extent):
        return False
    n_phi = grid.grid_shape[1]
    expected_phi = (2.0 * pi * np.arange(n_phi, dtype=np.float64)) / n_phi
    actual_phi = np.mod(np.arctan2(y[0, :], x[0, :]), 2.0 * pi)
    diff = np.angle(np.exp(1j * (actual_phi - expected_phi)))
    return bool(np.allclose(diff, 0.0, atol=1e-10))


def _polar_1d_radial_grid(grid: DetectorGrid) -> tuple[np.ndarray, np.ndarray]:
    x = grid.local_coords_2d[:, 0, 0]
    y = grid.local_coords_2d[:, 0, 1]
    radii_1d = np.hypot(x, y)
    radial_weights_1d = np.sum(grid.area_weights_2d, axis=1) / (2.0 * pi)
    return radii_1d, radial_weights_1d


def _spherical_carrier_delta_r(
    x: np.ndarray, y: np.ndarray, distance: float
) -> np.ndarray:
    r_sq = np.square(x) + np.square(y)
    return r_sq / (np.sqrt(distance**2 + r_sq) + distance)


def _apply_phase_reference(
    field_perp: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    distance: float,
    wave_number: float,
    phase_reference: PhaseReference,
    *,
    inverse: bool = False,
) -> np.ndarray:
    if phase_reference == "planar" or wave_number == 0.0:
        return field_perp
    if phase_reference != "spherical-subtracted":
        raise ValueError(
            f"Unknown phase_reference '{phase_reference}'. Expected 'spherical-subtracted' or 'planar'."
        )
    sign = 1.0 if inverse else -1.0
    delta_r = _spherical_carrier_delta_r(x, y, distance)
    carrier = np.exp(sign * 1j * wave_number * delta_r)
    if field_perp.ndim == 3:
        return field_perp * carrier[..., None]
    return field_perp * carrier


def _curvature_pair(
    curvature_inv: float, distance: float, *, from_residual: bool = False
) -> tuple[float, float]:
    if from_residual:
        residual = float(curvature_inv)
        total = (1.0 / distance) + residual
    else:
        total = float(curvature_inv)
        residual = total - (1.0 / distance)
    return total, residual


def _curvature_in_reference(
    total_curvature_inv: float, distance: float, phase_reference: PhaseReference
) -> float:
    if phase_reference == "planar":
        return float(total_curvature_inv)
    return float(total_curvature_inv - (1.0 / distance))


def _total_curvature_from_reference(
    ref_curvature_inv: float, distance: float, phase_reference: PhaseReference
) -> float:
    if phase_reference == "planar":
        return float(ref_curvature_inv)
    return float(ref_curvature_inv + (1.0 / distance))


def eval_lg_radial_basis(
    r: np.ndarray | float,
    waist: float,
    p: int,
    abs_l: int,
) -> np.ndarray:
    """Evaluates orthonormal radial Laguerre-Gauss function ``R_{p,|l|}(r; w)``
    satisfying ``int_0^inf R_{p,|l|} R_{p',|l|} r dr = delta_{p,p'}``.
    """
    if waist <= 0.0:
        raise ValueError(f"waist must be positive, got {waist}")
    if p < 0:
        raise ValueError(f"radial index p must be >= 0, got {p}")
    if abs_l < 0:
        raise ValueError(f"abs_l must be >= 0, got {abs_l}")

    r_arr = np.asarray(r, dtype=np.float64)
    xi = 2.0 * np.square(r_arr / waist)
    norm = (2.0 / waist) * float(
        np.exp(0.5 * (gammaln(p + 1) - gammaln(p + abs_l + 1)))
    )
    vortex_amp = np.power(np.sqrt(xi), abs_l) if abs_l > 0 else np.ones_like(xi)
    lag = eval_genlaguerre(p, abs_l, xi)
    return norm * vortex_amp * np.exp(-0.5 * xi) * lag


def eval_lg_mode_2d(
    x: np.ndarray,
    y: np.ndarray,
    waist: float,
    p: int,
    l: int,
    *,
    wave_number: float = 0.0,
    curvature_inv: float = 0.0,
    center_x: float = 0.0,
    center_y: float = 0.0,
) -> np.ndarray:
    """Evaluates unit-L2-norm 2D Laguerre-Gauss basis mode ``psi_{p,l}(x, y; w, kappa)``
    in the positive-frequency Fourier convention (``exp(+i l phi + i k kappa r^2 / 2)``).
    """
    dx = np.asarray(x, dtype=np.float64) - center_x
    dy = np.asarray(y, dtype=np.float64) - center_y
    r = np.hypot(dx, dy)
    radial = eval_lg_radial_basis(r, waist, p, abs(l)) / sqrt(2.0 * pi)

    if l == 0:
        azim = np.ones_like(r, dtype=np.complex128)
    else:
        phi = np.arctan2(dy, dx)
        azim = np.exp(1j * l * phi)

    if wave_number != 0.0 and curvature_inv != 0.0:
        curv = np.exp(0.5j * wave_number * curvature_inv * np.square(r))
        return radial * azim * curv

    return (radial * azim).astype(np.complex128)


def backpropagate_source_waist(
    waist: float,
    curvature_inv: float,
    detector_distance: float,
    wavelength: float,
) -> tuple[float, float, float, float]:
    """Inverts complex Gaussian beam parameter ``1/q = 1/R_c - i lambda / (pi w^2)``
    back to the source waist.

    Returns ``(source_waist, source_rayleigh_range, waist_axial_offset, gouy_phase_rad)``
    where ``waist_axial_offset = detector_distance - Re(q)`` (``0`` when waist is at origin).
    """
    if waist <= 0.0:
        raise ValueError(f"waist must be positive, got {waist}")
    if wavelength <= 0.0:
        raise ValueError(f"wavelength must be positive, got {wavelength}")

    inv_q = complex(float(curvature_inv), -float(wavelength) / (pi * waist**2))
    q_det = 1.0 / inv_q
    source_rayleigh_range = float(q_det.imag)
    source_waist = float(sqrt(max(0.0, wavelength * source_rayleigh_range / pi)))
    waist_axial_offset = float(detector_distance - q_det.real)
    gouy_phase_rad = float(atan2(q_det.real, q_det.imag))
    return source_waist, source_rayleigh_range, waist_axial_offset, gouy_phase_rad


@dataclass(frozen=True)
class LGBeamParameters:
    """Fitted or analytical transverse LG basis parameters and back-propagated source waist."""

    waist: float
    curvature_inv: float
    residual_curvature_inv: float
    curvature_radius: float
    center_x: float
    center_y: float
    source_waist: float
    source_rayleigh_range: float
    waist_axial_offset: float
    gouy_phase_rad: float
    method: str
    phase_reference: PhaseReference
    objective_value: float | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "waist": _json_safe_float(self.waist),
            "curvature_inv": _json_safe_float(self.curvature_inv),
            "residual_curvature_inv": _json_safe_float(self.residual_curvature_inv),
            "curvature_radius": _json_safe_float(self.curvature_radius),
            "center_x": _json_safe_float(self.center_x),
            "center_y": _json_safe_float(self.center_y),
            "source_waist": _json_safe_float(self.source_waist),
            "source_rayleigh_range": _json_safe_float(self.source_rayleigh_range),
            "waist_axial_offset": _json_safe_float(self.waist_axial_offset),
            "gouy_phase_rad": _json_safe_float(self.gouy_phase_rad),
            "method": self.method,
            "phase_reference": self.phase_reference,
            "objective_value": (
                None
                if self.objective_value is None
                else _json_safe_float(self.objective_value)
            ),
        }


@dataclass(frozen=True)
class LGModeRecord:
    """Single populated Laguerre-Gauss mode summary entry."""

    p: int
    l: int
    power_total: float
    power_x: float
    power_y: float
    power_plus: float
    power_minus: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "p": int(self.p),
            "l": int(self.l),
            "mode_order": int(2 * self.p + abs(self.l) + 1),
            "power_total": float(self.power_total),
            "power_x": float(self.power_x),
            "power_y": float(self.power_y),
            "power_plus": float(self.power_plus),
            "power_minus": float(self.power_minus),
        }


@dataclass(frozen=True)
class LGModeDecomposition:
    """Complete circular Laguerre-Gauss modal decomposition on a 2D detector grid."""

    p_values: np.ndarray
    l_values: np.ndarray
    beam_params: LGBeamParameters
    omega: float
    wavelength: float
    detector_distance: float
    projection_method: ProjectionMethod
    phase_reference: PhaseReference
    coeffs_x: np.ndarray
    coeffs_y: np.ndarray
    coeffs_plus: np.ndarray
    coeffs_minus: np.ndarray
    power_fraction_total: np.ndarray
    power_fraction_x: np.ndarray
    power_fraction_y: np.ndarray
    power_fraction_plus: np.ndarray
    power_fraction_minus: np.ndarray
    azimuthal_power_basis_independent: np.ndarray
    azimuthal_power_modal: np.ndarray
    power_x_fraction: float
    power_y_fraction: float
    power_plus_fraction: float
    power_minus_fraction: float
    longitudinal_power_fraction: float
    captured_power_fraction: float
    complex_l2_residual: float
    amplitude_l2_residual: float
    m2_modal: float
    oam_per_photon_lg: float
    dominant_mode: tuple[int, int]
    dominant_mode_power: float
    top_modes: tuple[LGModeRecord, ...]
    gram_max_error: float
    gram_condition_number: float
    reconstructed_field_2d: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        l_vals = [int(v) for v in self.l_values.tolist()]
        return {
            "omega": float(self.omega),
            "wavelength": float(self.wavelength),
            "detector_distance": float(self.detector_distance),
            "p_max": int(self.p_values[-1]),
            "l_max": int(np.max(np.abs(self.l_values))),
            "projection_method": self.projection_method,
            "phase_reference": self.phase_reference,
            "beam_params": self.beam_params.to_summary_dict(),
            "power_x_fraction": float(self.power_x_fraction),
            "power_y_fraction": float(self.power_y_fraction),
            "power_plus_fraction": float(self.power_plus_fraction),
            "power_minus_fraction": float(self.power_minus_fraction),
            "longitudinal_power_fraction": float(self.longitudinal_power_fraction),
            "captured_power_fraction": float(self.captured_power_fraction),
            "complex_l2_residual": float(self.complex_l2_residual),
            "amplitude_l2_residual": float(self.amplitude_l2_residual),
            "m2_modal": float(self.m2_modal),
            "oam_per_photon_lg": float(self.oam_per_photon_lg),
            "dominant_mode": {
                "p": int(self.dominant_mode[0]),
                "l": int(self.dominant_mode[1]),
                "power_fraction": float(self.dominant_mode_power),
            },
            "azimuthal_spectrum_basis_independent": {
                str(ell): float(val)
                for ell, val in zip(
                    l_vals, self.azimuthal_power_basis_independent.tolist(), strict=True
                )
            },
            "azimuthal_spectrum_modal": {
                str(ell): float(val)
                for ell, val in zip(
                    l_vals, self.azimuthal_power_modal.tolist(), strict=True
                )
            },
            "top_modes": [m.to_summary_dict() for m in self.top_modes],
            "gram_max_error": float(self.gram_max_error),
            "gram_condition_number": _json_safe_float(self.gram_condition_number),
        }


@dataclass(frozen=True)
class LGHypothesisReport:
    """Five-part single-plane verification score for paraxial LG beam behavior."""

    decomposition: LGModeDecomposition
    target_p: int
    target_l: int
    azimuthal_purity_target_l: float
    sideband_pm2_power: float
    target_mode_purity: float
    top3_cumulative_power: float
    top5_cumulative_power: float
    m2_ideal: float
    analytical_waist: float | None
    analytical_curvature_inv: float | None
    analytical_source_waist: float | None
    waist_rel_error: float | None
    source_waist_rel_error: float | None
    curvature_rel_error: float | None
    waist_offset_in_rayleighs: float | None
    oam_per_photon_direct_lab: float
    oam_discrepancy: float
    checks: dict[str, bool | None]
    classification: Literal[
        "clean_single_mode",
        "clean_radial_superposition",
        "clean_multimode_superposition",
        "distorted_or_noisy",
    ]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "target_p": int(self.target_p),
            "target_l": int(self.target_l),
            "azimuthal_purity_target_l": float(self.azimuthal_purity_target_l),
            "sideband_pm2_power": float(self.sideband_pm2_power),
            "target_mode_purity": float(self.target_mode_purity),
            "top3_cumulative_power": float(self.top3_cumulative_power),
            "top5_cumulative_power": float(self.top5_cumulative_power),
            "m2_ideal": float(self.m2_ideal),
            "analytical_waist": (
                None
                if self.analytical_waist is None
                else _json_safe_float(self.analytical_waist)
            ),
            "analytical_curvature_inv": (
                None
                if self.analytical_curvature_inv is None
                else _json_safe_float(self.analytical_curvature_inv)
            ),
            "analytical_source_waist": (
                None
                if self.analytical_source_waist is None
                else _json_safe_float(self.analytical_source_waist)
            ),
            "waist_rel_error": (
                None
                if self.waist_rel_error is None
                else _json_safe_float(self.waist_rel_error)
            ),
            "source_waist_rel_error": (
                None
                if self.source_waist_rel_error is None
                else _json_safe_float(self.source_waist_rel_error)
            ),
            "curvature_rel_error": (
                None
                if self.curvature_rel_error is None
                else _json_safe_float(self.curvature_rel_error)
            ),
            "waist_offset_in_rayleighs": (
                None
                if self.waist_offset_in_rayleighs is None
                else _json_safe_float(self.waist_offset_in_rayleighs)
            ),
            "oam_per_photon_direct_lab": float(self.oam_per_photon_direct_lab),
            "oam_discrepancy": float(self.oam_discrepancy),
            "checks": dict(self.checks),
            "classification": self.classification,
            "decomposition": self.decomposition.to_summary_dict(),
        }


@dataclass(frozen=True)
class GouyPhasePairCheck:
    """Inter-modal relative Gouy phase comparison between two modes across two planes."""

    plane_index: int
    distance_1: float
    distance_2: float
    channel: str
    mode_a: tuple[int, int]
    mode_b: tuple[int, int]
    delta_order: int
    measured_phase_diff_rad: float
    predicted_phase_diff_rad: float
    phase_error_rad: float
    passed: bool

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "plane_index": int(self.plane_index),
            "distance_1": float(self.distance_1),
            "distance_2": float(self.distance_2),
            "channel": self.channel,
            "mode_a": {"p": int(self.mode_a[0]), "l": int(self.mode_a[1])},
            "mode_b": {"p": int(self.mode_b[0]), "l": int(self.mode_b[1])},
            "delta_order": int(self.delta_order),
            "measured_phase_diff_rad": float(self.measured_phase_diff_rad),
            "predicted_phase_diff_rad": float(self.predicted_phase_diff_rad),
            "phase_error_rad": float(self.phase_error_rad),
            "passed": bool(self.passed),
        }


@dataclass(frozen=True)
class MultiPlaneGouyReport:
    """Multi-plane LG propagation & Gouy-phase invariance report."""

    distances: np.ndarray
    waists: np.ndarray
    source_waists: np.ndarray
    rayleigh_ranges: np.ndarray
    gouy_phases_rad: np.ndarray
    source_waist_rel_spread: float
    max_modal_power_drift: float
    l1_modal_power_drift: float
    tracked_modes: tuple[tuple[int, int], ...]
    top_mode_powers_by_plane: np.ndarray
    gouy_test_applicable: bool
    gouy_pair_checks: tuple[GouyPhasePairCheck, ...]
    max_gouy_phase_error_rad: float | None
    invariance_passed: bool

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "distances": [float(v) for v in self.distances.tolist()],
            "waists": [float(v) for v in self.waists.tolist()],
            "source_waists": [float(v) for v in self.source_waists.tolist()],
            "rayleigh_ranges": [float(v) for v in self.rayleigh_ranges.tolist()],
            "gouy_phases_rad": [float(v) for v in self.gouy_phases_rad.tolist()],
            "source_waist_rel_spread": float(self.source_waist_rel_spread),
            "max_modal_power_drift": float(self.max_modal_power_drift),
            "l1_modal_power_drift": float(self.l1_modal_power_drift),
            "tracked_modes": [
                {"p": int(p), "l": int(l)} for p, l in self.tracked_modes
            ],
            "top_mode_powers_by_plane": self.top_mode_powers_by_plane.tolist(),
            "gouy_test_applicable": bool(self.gouy_test_applicable),
            "gouy_pair_checks": [c.to_summary_dict() for c in self.gouy_pair_checks],
            "max_gouy_phase_error_rad": (
                None
                if self.max_gouy_phase_error_rad is None
                else float(self.max_gouy_phase_error_rad)
            ),
            "invariance_passed": bool(self.invariance_passed),
        }


def _evaluate_basis_matrix_2d(
    x_flat: np.ndarray,
    y_flat: np.ndarray,
    waist: float,
    p_max: int,
    l_max: int,
    *,
    wave_number: float,
    curvature_inv: float,
    center_x: float,
    center_y: float,
) -> np.ndarray:
    """Evaluates flattened orthonormal LG basis matrix ``Psi`` of shape
    ``(N_pix, (p_max + 1) * (2 * l_max + 1))`` ordered by ``(p, l)``.
    """
    dx = x_flat - center_x
    dy = y_flat - center_y
    r = np.hypot(dx, dy)
    n_pix = len(x_flat)
    n_p = p_max + 1
    n_l = 2 * l_max + 1

    radial_by_abs_l = np.empty((l_max + 1, n_p, n_pix), dtype=np.float64)
    for abs_l in range(l_max + 1):
        for p in range(n_p):
            radial_by_abs_l[abs_l, p] = eval_lg_radial_basis(r, waist, p, abs_l) / sqrt(
                2.0 * pi
            )

    phi = np.arctan2(dy, dx) if l_max > 0 else np.zeros_like(r)
    curv = (
        np.exp(0.5j * wave_number * curvature_inv * np.square(r))
        if (wave_number != 0.0 and curvature_inv != 0.0)
        else np.ones(n_pix, dtype=np.complex128)
    )

    azim_by_l = np.empty((n_l, n_pix), dtype=np.complex128)
    for idx_l, ell in enumerate(range(-l_max, l_max + 1)):
        if ell == 0:
            azim_by_l[idx_l] = curv
        else:
            azim_by_l[idx_l] = np.exp(1j * ell * phi) * curv

    psi = np.empty((n_pix, n_p * n_l), dtype=np.complex128)
    for p in range(n_p):
        for idx_l, ell in enumerate(range(-l_max, l_max + 1)):
            psi[:, p * n_l + idx_l] = radial_by_abs_l[abs(ell), p] * azim_by_l[idx_l]
    return psi


def compute_basis_gram_matrix(
    grid: DetectorGrid,
    waist: float,
    p_max: int,
    l_max: int,
    *,
    center_x: float = 0.0,
    center_y: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """Computes the basis Gram matrix ``G_{ab} = int psi_a^* psi_b dA``,
    its max deviation ``||G - I||_inf``, and condition number ``cond(G)``.
    """
    if waist <= 0.0:
        raise ValueError(f"waist must be positive, got {waist}")
    if p_max < 0 or l_max < 0:
        raise ValueError(f"p_max and l_max must be >= 0, got ({p_max}, {l_max})")

    n_p = p_max + 1
    n_l = 2 * l_max + 1
    n_modes = n_p * n_l

    if _is_centered_uniform_polar(grid, center_x, center_y):
        n_phi = grid.grid_shape[1]
        max_safe_l = (n_phi - 1) // 2
        if l_max <= max_safe_l:
            radii_1d, radial_weights_1d = _polar_1d_radial_grid(grid)
            gram = np.zeros((n_modes, n_modes), dtype=np.complex128)
            sqrt_wr = np.sqrt(radial_weights_1d)
            for abs_l in range(l_max + 1):
                rad_block = np.empty((len(radii_1d), n_p), dtype=np.float64)
                for p in range(n_p):
                    rad_block[:, p] = sqrt_wr * eval_lg_radial_basis(
                        radii_1d, waist, p, abs_l
                    )
                block_gram = rad_block.T @ rad_block
                ells = (0,) if abs_l == 0 else (-abs_l, abs_l)
                for ell in ells:
                    idx_l = ell + l_max
                    indices = [p * n_l + idx_l for p in range(n_p)]
                    gram[np.ix_(indices, indices)] = block_gram
            max_err = float(np.max(np.abs(gram - np.eye(n_modes))))
            cond = float(np.linalg.cond(gram))
            return gram, max_err, cond

    x_flat = grid.local_coords_2d[..., 0].reshape(-1)
    y_flat = grid.local_coords_2d[..., 1].reshape(-1)
    sqrt_wa = np.sqrt(grid.area_weights_2d.reshape(-1))
    psi = _evaluate_basis_matrix_2d(
        x_flat,
        y_flat,
        waist,
        p_max,
        l_max,
        wave_number=0.0,
        curvature_inv=0.0,
        center_x=center_x,
        center_y=center_y,
    )
    weighted_psi = sqrt_wa[:, None] * psi
    gram = weighted_psi.conj().T @ weighted_psi
    max_err = float(np.max(np.abs(gram - np.eye(n_modes))))
    cond = float(np.linalg.cond(gram))
    return gram, max_err, cond


def _azimuthal_fft_power_from_polar(
    ex_pol: np.ndarray,
    ey_pol: np.ndarray,
    radial_weights_1d: np.ndarray,
    l_values: np.ndarray,
    norm_power: float,
) -> np.ndarray:
    n_phi = ex_pol.shape[1]
    fft_x = np.fft.fft(ex_pol, axis=1) / n_phi
    fft_y = np.fft.fft(ey_pol, axis=1) / n_phi
    powers = np.empty(len(l_values), dtype=np.float64)
    for idx, ell in enumerate(l_values):
        col = int(ell % n_phi)
        radial_density = np.abs(fft_x[:, col]) ** 2 + np.abs(fft_y[:, col]) ** 2
        powers[idx] = (2.0 * pi / norm_power) * float(
            np.sum(radial_weights_1d * radial_density)
        )
    return powers


def compute_azimuthal_oam_spectrum(
    grid: DetectorGrid,
    electric_field: np.ndarray,
    omega: float,
    *,
    l_max: int = 6,
    center_x: float = 0.0,
    center_y: float = 0.0,
    distance: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes basis-independent azimuthal OAM spectrum ``(l_values, P_l)``
    via exact 1D azimuthal FFT (directly on centered polar grids, or via
    carrier-compensated cubic interpolation onto an inscribed polar disk on
    rectangular grids).
    """
    if l_max < 0:
        raise ValueError(f"l_max must be >= 0, got {l_max}")
    if omega <= 0.0:
        raise ValueError(f"omega must be positive, got {omega}")

    e_2d = _extract_electric_field_2d(grid, electric_field)
    e_perp = e_2d[..., :2]
    l_values = np.arange(-l_max, l_max + 1, dtype=np.int64)

    if _is_centered_uniform_polar(grid, center_x, center_y):
        n_phi = grid.grid_shape[1]
        max_safe_l = (n_phi - 1) // 2
        if l_max > max_safe_l:
            raise ValueError(
                f"l_max={l_max} exceeds Nyquist-safe limit (n_phi - 1) // 2 = {max_safe_l} "
                f"for polar grid with n_phi={n_phi}."
            )
        _, radial_weights_1d = _polar_1d_radial_grid(grid)
        total_power = float(
            np.sum(grid.area_weights_2d * np.sum(np.abs(e_perp) ** 2, axis=-1))
        )
        if total_power <= 0.0:
            return l_values, np.zeros_like(l_values, dtype=np.float64)

        return l_values, _azimuthal_fft_power_from_polar(
            e_perp[..., 0], e_perp[..., 1], radial_weights_1d, l_values, total_power
        )

    dist = _resolve_detector_distance(grid, distance)
    wave_number = float(omega) / c
    x = grid.local_coords_2d[..., 0]
    y = grid.local_coords_2d[..., 1]
    e_smooth = _apply_phase_reference(
        e_perp, x, y, dist, wave_number, "spherical-subtracted", inverse=False
    )

    if grid.is_polar:
        radii_1d, _ = _polar_1d_radial_grid(grid)
        n_phi = grid.grid_shape[1]
        angles_1d = (2.0 * pi * np.arange(n_phi, dtype=np.float64)) / n_phi
        r_inscribed = max(0.0, float(radii_1d[-1]) - hypot(center_x, center_y))
        if r_inscribed <= 0.0:
            return l_values, np.zeros_like(l_values, dtype=np.float64)

        phi_wrapped = np.concatenate((angles_1d, [2.0 * pi]))
        e_wrapped = np.concatenate((e_smooth, e_smooth[:, :1, :]), axis=1)
        r_with_zero = np.concatenate(([0.0], radii_1d))
        r_scale = max(float(r_with_zero[-1]), 1.0)
        e_scale = max(float(np.max(np.abs(e_smooth))), 1e-30)
        center_val = np.mean(e_smooth[0, :, :], axis=0, keepdims=True)
        center_row = np.broadcast_to(center_val, (1, n_phi + 1, 2)).copy()
        e_polar_padded = np.concatenate((center_row, e_wrapped), axis=0) / e_scale

        n_r_aux = max(48, grid.grid_shape[0])
        n_phi_aux = max(64, 4 * l_max + 16)
        if n_phi_aux % 2 != 0:
            n_phi_aux += 1
        xi_gl, w_gl = np.polynomial.legendre.leggauss(n_r_aux)
        r_aux_1d = 0.5 * r_inscribed * (xi_gl + 1.0)
        wr_aux_1d = 0.5 * r_inscribed * r_aux_1d * w_gl
        phi_aux_1d = (2.0 * pi * np.arange(n_phi_aux, dtype=np.float64)) / n_phi_aux
        r_grid, phi_grid = np.meshgrid(r_aux_1d, phi_aux_1d, indexing="ij")
        pts_x = center_x + r_grid * np.cos(phi_grid)
        pts_y = center_y + r_grid * np.sin(phi_grid)
        q_r = (np.hypot(pts_x, pts_y) / r_scale).ravel()
        q_phi = np.mod(np.arctan2(pts_y, pts_x), 2.0 * pi).ravel()
        query_polar = np.stack((q_r, q_phi), axis=-1)

        interp_method = (
            "cubic" if min(len(r_with_zero), len(phi_wrapped)) >= 4 else "linear"
        )

        def _interp_polar_complex(field_2d: np.ndarray) -> np.ndarray:
            interp_re = RegularGridInterpolator(
                (r_with_zero / r_scale, phi_wrapped),
                np.real(field_2d),
                method=interp_method,
                bounds_error=False,
                fill_value=0.0,
            )
            interp_im = RegularGridInterpolator(
                (r_with_zero / r_scale, phi_wrapped),
                np.imag(field_2d),
                method=interp_method,
                bounds_error=False,
                fill_value=0.0,
            )
            return (interp_re(query_polar) + 1j * interp_im(query_polar)).reshape(
                n_r_aux, n_phi_aux
            ) * e_scale

        ex_pol = _interp_polar_complex(e_polar_padded[..., 0])
        ey_pol = _interp_polar_complex(e_polar_padded[..., 1])
        disk_power = (2.0 * pi / n_phi_aux) * float(
            np.sum(wr_aux_1d[:, None] * (np.abs(ex_pol) ** 2 + np.abs(ey_pol) ** 2))
        )
        if disk_power <= 0.0:
            return l_values, np.zeros_like(l_values, dtype=np.float64)
        return l_values, _azimuthal_fft_power_from_polar(
            ex_pol, ey_pol, wr_aux_1d, l_values, disk_power
        )

    xs = x[:, 0]
    ys = y[0, :]
    x_order = np.argsort(xs)
    y_order = np.argsort(ys)
    xs_sorted = xs[x_order]
    ys_sorted = ys[y_order]
    e_sorted = e_smooth[np.ix_(x_order, y_order)]

    r_inscribed = min(
        float(center_x - xs_sorted[0]),
        float(xs_sorted[-1] - center_x),
        float(center_y - ys_sorted[0]),
        float(ys_sorted[-1] - center_y),
    )
    if r_inscribed <= 0.0:
        return l_values, np.zeros_like(l_values, dtype=np.float64)

    xy_scale = max(
        float(np.max(np.abs(xs_sorted))),
        float(np.max(np.abs(ys_sorted))),
        1.0,
    )
    e_scale = max(float(np.max(np.abs(e_sorted))), 1e-30)
    e_sorted_norm = e_sorted / e_scale

    n_r = max(48, min(grid.grid_shape))
    n_phi = max(64, 4 * l_max + 16)
    if n_phi % 2 != 0:
        n_phi += 1

    xi_gl, w_gl = np.polynomial.legendre.leggauss(n_r)
    radii_1d = 0.5 * r_inscribed * (xi_gl + 1.0)
    radial_weights_1d = 0.5 * r_inscribed * radii_1d * w_gl
    angles_1d = (2.0 * pi * np.arange(n_phi, dtype=np.float64)) / n_phi
    r_grid, phi_grid = np.meshgrid(radii_1d, angles_1d, indexing="ij")
    pts_x = center_x + r_grid * np.cos(phi_grid)
    pts_y = center_y + r_grid * np.sin(phi_grid)
    query_pts = np.stack((pts_x.ravel() / xy_scale, pts_y.ravel() / xy_scale), axis=-1)

    interp_method = "cubic" if min(len(xs_sorted), len(ys_sorted)) >= 4 else "linear"

    def _interp_complex(field_2d: np.ndarray) -> np.ndarray:
        interp_re = RegularGridInterpolator(
            (xs_sorted / xy_scale, ys_sorted / xy_scale),
            np.real(field_2d),
            method=interp_method,
            bounds_error=False,
            fill_value=0.0,
        )
        interp_im = RegularGridInterpolator(
            (xs_sorted / xy_scale, ys_sorted / xy_scale),
            np.imag(field_2d),
            method=interp_method,
            bounds_error=False,
            fill_value=0.0,
        )
        vals = interp_re(query_pts) + 1j * interp_im(query_pts)
        return vals.reshape(n_r, n_phi) * e_scale

    ex_pol = _interp_complex(e_sorted_norm[..., 0])
    ey_pol = _interp_complex(e_sorted_norm[..., 1])
    disk_power = (2.0 * pi / n_phi) * float(
        np.sum(radial_weights_1d[:, None] * (np.abs(ex_pol) ** 2 + np.abs(ey_pol) ** 2))
    )
    if disk_power <= 0.0:
        return l_values, np.zeros_like(l_values, dtype=np.float64)

    return l_values, _azimuthal_fft_power_from_polar(
        ex_pol, ey_pol, radial_weights_1d, l_values, disk_power
    )


def _estimate_moments_params(
    grid: DetectorGrid,
    e_perp: np.ndarray,
    distance: float,
    wave_number: float,
    target_p: int,
    target_l: int,
    fit_center: bool,
    phase_reference: PhaseReference,
) -> tuple[float, float, float, float]:
    """Closed-form moment estimator returning ``(waist, ref_curvature_inv, cx, cy)``."""
    x = grid.local_coords_2d[..., 0]
    y = grid.local_coords_2d[..., 1]
    wa = grid.area_weights_2d
    intensity = np.sum(np.abs(e_perp) ** 2, axis=-1)
    weights = wa * intensity
    total_power = float(np.sum(weights))
    if total_power <= 0.0:
        raise ValueError(
            "Transverse electric field has zero power on detector; cannot fit LG basis parameters."
        )

    if fit_center:
        cx = float(np.sum(weights * x) / total_power)
        cy = float(np.sum(weights * y) / total_power)
    else:
        cx = 0.0
        cy = 0.0

    dx = x - cx
    dy = y - cy
    r_sq = np.square(dx) + np.square(dy)
    mean_r_sq = float(np.sum(weights * r_sq) / total_power)
    mode_order = max(1, 2 * target_p + abs(target_l) + 1)
    wavelength = (2.0 * pi) / wave_number
    min_w = 1e-6 * max(float(grid.parameters.transverse_extent()), wavelength)
    w_mom = max(min_w, float(sqrt(2.0 * max(mean_r_sq, 0.0) / mode_order)))

    # Remove spherical (or parabolic) carrier before taking radial derivative so
    # residual curvature kappa_res is smooth and free of 2*pi phase wraps.
    if phase_reference == "planar":
        carrier_inv = np.exp(
            -0.5j * wave_number * (np.square(x) + np.square(y)) / distance
        )
        e_grad_in = e_perp * carrier_inv[..., None]
    else:
        e_grad_in = _apply_phase_reference(
            e_perp, x, y, distance, wave_number, "spherical-subtracted", inverse=False
        )

    if grid.is_polar:
        radii_1d, _ = _polar_1d_radial_grid(grid)
        edge_order = 2 if len(radii_1d) >= 3 else 1
        dE_dr = np.gradient(e_grad_in, radii_1d, axis=0, edge_order=edge_order)
        if abs(cx) < 1e-12 and abs(cy) < 1e-12:
            r_dE_dr = radii_1d[:, None, None] * dE_dr
        else:
            n_phi = grid.grid_shape[1]
            phi_1d = np.arctan2(y[0, :], x[0, :])
            m_freqs = np.fft.fftfreq(n_phi, d=1.0 / n_phi)
            if n_phi % 2 == 0:
                m_freqs[n_phi // 2] = 0.0
            dE_dphi = np.fft.ifft(
                1j * m_freqs[None, :, None] * np.fft.fft(e_grad_in, axis=1), axis=1
            )
            cos_phi = np.cos(phi_1d)[None, :, None]
            sin_phi = np.sin(phi_1d)[None, :, None]
            r_grid = radii_1d[:, None, None]
            r_dE_dr = (r_grid - (cx * cos_phi + cy * sin_phi)) * dE_dr + (
                (cx * sin_phi - cy * cos_phi) / r_grid
            ) * dE_dphi
    else:
        xs = x[:, 0]
        ys = y[0, :]
        edge_x = 2 if len(xs) >= 3 else 1
        edge_y = 2 if len(ys) >= 3 else 1
        dE_dx = np.gradient(e_grad_in, xs, axis=0, edge_order=edge_x)
        dE_dy = np.gradient(e_grad_in, ys, axis=1, edge_order=edge_y)
        r_dE_dr = dx[..., None] * dE_dx + dy[..., None] * dE_dy

    imag_prod = np.sum(np.imag(np.conjugate(e_grad_in) * r_dE_dr), axis=-1)
    denom = wave_number * float(np.sum(weights * r_sq))
    if denom > 0.0:
        kappa_res_mom = float(np.sum(wa * imag_prod) / denom)
    else:
        kappa_res_mom = 0.0

    if phase_reference == "planar":
        ref_curvature_inv = (1.0 / distance) + kappa_res_mom
    else:
        ref_curvature_inv = kappa_res_mom
    return w_mom, ref_curvature_inv, cx, cy


def fit_lg_basis_parameters(
    grid: DetectorGrid,
    electric_field: np.ndarray,
    omega: float,
    *,
    distance: float | None = None,
    p_max: int = 8,
    l_max: int = 6,
    target_p: int = 0,
    target_l: int = 0,
    method: FitMethod = "optimize",
    objective: FitObjective = "m2",
    fit_center: bool = False,
    phase_reference: PhaseReference = "spherical-subtracted",
    analytical_scaling: ParaxialScalingResult | None = None,
) -> LGBeamParameters:
    """Fits circular LG basis parameters ``(w, 1/R_c, x_0, y_0)`` and back-propagates
    the source waist ``w_0,rec`` via the complex Gaussian ``q``-parameter.
    """
    if omega <= 0.0:
        raise ValueError(f"omega must be positive, got {omega}")
    if p_max < 0 or l_max < 0:
        raise ValueError(f"p_max and l_max must be >= 0, got ({p_max}, {l_max})")
    if target_p < 0:
        raise ValueError(f"target_p must be >= 0, got {target_p}")

    dist = _resolve_detector_distance(grid, distance)
    wave_number = float(omega) / c
    wavelength = (2.0 * pi) / wave_number
    e_2d = _extract_electric_field_2d(grid, electric_field)
    e_perp = e_2d[..., :2]

    if method == "analytical":
        if analytical_scaling is None:
            raise ValueError(
                "analytical_scaling must be provided when method='analytical'"
            )
        w_fit = float(analytical_scaling.beam_radius_at(dist))
        r_c = float(analytical_scaling.curvature_radius_at(dist))
        curv_total = 0.0 if not np.isfinite(r_c) or r_c == 0.0 else (1.0 / r_c)
        curv_total, curv_res = _curvature_pair(curv_total, dist, from_residual=False)
        src_w, src_zr, offset, gouy = backpropagate_source_waist(
            w_fit, curv_total, dist, wavelength
        )
        return LGBeamParameters(
            waist=w_fit,
            curvature_inv=curv_total,
            residual_curvature_inv=curv_res,
            curvature_radius=(
                inf if isclose(curv_total, 0.0, abs_tol=1e-18) else 1.0 / curv_total
            ),
            center_x=0.0,
            center_y=0.0,
            source_waist=src_w,
            source_rayleigh_range=src_zr,
            waist_axial_offset=offset,
            gouy_phase_rad=gouy,
            method="analytical",
            phase_reference=phase_reference,
            objective_value=None,
        )

    w_mom, ref_curv_mom, cx_mom, cy_mom = _estimate_moments_params(
        grid,
        e_perp,
        dist,
        wave_number,
        target_p,
        target_l,
        fit_center,
        phase_reference,
    )

    if method == "moments":
        curv_total = _total_curvature_from_reference(
            ref_curv_mom, dist, phase_reference
        )
        curv_total, curv_res = _curvature_pair(curv_total, dist, from_residual=False)
        src_w, src_zr, offset, gouy = backpropagate_source_waist(
            w_mom, curv_total, dist, wavelength
        )
        return LGBeamParameters(
            waist=w_mom,
            curvature_inv=curv_total,
            residual_curvature_inv=curv_res,
            curvature_radius=(
                inf if isclose(curv_total, 0.0, abs_tol=1e-18) else 1.0 / curv_total
            ),
            center_x=cx_mom,
            center_y=cy_mom,
            source_waist=src_w,
            source_rayleigh_range=src_zr,
            waist_axial_offset=offset,
            gouy_phase_rad=gouy,
            method="moments",
            phase_reference=phase_reference,
            objective_value=None,
        )

    if method != "optimize":
        raise ValueError(
            f"Unknown fit_method '{method}'. Expected 'optimize', 'moments', or 'analytical'."
        )

    if objective == "target-purity" and (target_p > p_max or abs(target_l) > l_max):
        raise ValueError(
            f"Target mode (p={target_p}, l={target_l}) lies outside [0..{p_max}] x [{-l_max}..{l_max}]."
        )

    x = grid.local_coords_2d[..., 0]
    y = grid.local_coords_2d[..., 1]
    wa = grid.area_weights_2d
    e_ref = _apply_phase_reference(
        e_perp, x, y, dist, wave_number, phase_reference, inverse=False
    )
    total_power = float(np.sum(wa * np.sum(np.abs(e_ref) ** 2, axis=-1)))
    if total_power <= 0.0:
        raise ValueError("Transverse electric field has zero power on detector.")

    n_p = p_max + 1
    n_l = 2 * l_max + 1
    order_grid = np.empty((n_p, n_l), dtype=np.float64)
    for p in range(n_p):
        for idx_l, ell in enumerate(range(-l_max, l_max + 1)):
            order_grid[p, idx_l] = float(2 * p + abs(ell) + 1)
    n_pen = float(2 * (p_max + 1) + l_max + 1)
    target_col = target_l + l_max

    use_polar_fast = _is_centered_uniform_polar(grid, cx_mom, cy_mom) and not fit_center
    if use_polar_fast:
        n_phi = grid.grid_shape[1]
        max_safe_l = (n_phi - 1) // 2
        if l_max > max_safe_l:
            use_polar_fast = False

    if use_polar_fast:
        n_phi = grid.grid_shape[1]
        radii_1d, radial_weights_1d = _polar_1d_radial_grid(grid)
        r_sq_1d = np.square(radii_1d)
        fft_x = np.fft.fft(e_ref[..., 0], axis=1) / n_phi
        fft_y = np.fft.fft(e_ref[..., 1], axis=1) / n_phi
        ell_cols = [int(ell % n_phi) for ell in range(-l_max, l_max + 1)]
        fft_x_sel = fft_x[:, ell_cols] * (sqrt(2.0 * pi) * radial_weights_1d[:, None])
        fft_y_sel = fft_y[:, ell_cols] * (sqrt(2.0 * pi) * radial_weights_1d[:, None])
        ells = list(range(-l_max, l_max + 1))

        def _eval_power_grid(w_cand: float, ref_curv_cand: float) -> np.ndarray:
            curv_conj = np.exp(-0.5j * wave_number * ref_curv_cand * r_sq_1d)
            rad_by_abs_l = np.empty((l_max + 1, n_p, len(radii_1d)), dtype=np.float64)
            for abs_l in range(l_max + 1):
                for p in range(n_p):
                    rad_by_abs_l[abs_l, p] = eval_lg_radial_basis(
                        radii_1d, w_cand, p, abs_l
                    )
            power_mat = np.empty((n_p, n_l), dtype=np.float64)
            for idx_l, ell in enumerate(ells):
                rad_block = rad_by_abs_l[abs(ell)]
                cx_vec = rad_block @ (curv_conj * fft_x_sel[:, idx_l])
                cy_vec = rad_block @ (curv_conj * fft_y_sel[:, idx_l])
                power_mat[:, idx_l] = (
                    np.abs(cx_vec) ** 2 + np.abs(cy_vec) ** 2
                ) / total_power
            return power_mat
    else:
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        e_weighted = wa.reshape(-1, 1) * e_ref.reshape(-1, 2)

        def _eval_power_grid_2d(
            w_cand: float, ref_curv_cand: float, cx_cand: float, cy_cand: float
        ) -> np.ndarray:
            psi = _evaluate_basis_matrix_2d(
                x_flat,
                y_flat,
                w_cand,
                p_max,
                l_max,
                wave_number=wave_number,
                curvature_inv=ref_curv_cand,
                center_x=cx_cand,
                center_y=cy_cand,
            )
            coeffs = psi.conj().T @ e_weighted
            powers = (
                np.abs(coeffs[:, 0]) ** 2 + np.abs(coeffs[:, 1]) ** 2
            ) / total_power
            return powers.reshape(n_p, n_l)

    w_scale = w_mom
    curv_scale = 0.5 * wave_number * (w_scale**2)

    def _loss(vec: np.ndarray) -> float:
        w_cand = w_scale * float(np.exp(vec[0]))
        ref_curv_cand = ref_curv_mom + float(vec[1]) / curv_scale
        if fit_center:
            cx_cand = cx_mom + float(vec[2]) * w_scale
            cy_cand = cy_mom + float(vec[3]) * w_scale
            power_mat = _eval_power_grid_2d(w_cand, ref_curv_cand, cx_cand, cy_cand)
        elif use_polar_fast:
            power_mat = _eval_power_grid(w_cand, ref_curv_cand)
        else:
            power_mat = _eval_power_grid_2d(w_cand, ref_curv_cand, cx_mom, cy_mom)

        if objective == "m2":
            captured = float(np.sum(power_mat))
            unmodeled = max(0.0, 1.0 - captured)
            return float(np.sum(order_grid * power_mat)) + n_pen * unmodeled
        if objective == "target-purity":
            return -float(power_mat[target_p, target_col])
        raise ValueError(
            f"Unknown fit_objective '{objective}'. Expected 'm2' or 'target-purity'."
        )

    x0_candidates = [np.zeros(4 if fit_center else 2, dtype=np.float64)]
    if analytical_scaling is not None:
        w_an = float(analytical_scaling.beam_radius_at(dist))
        rc_an = float(analytical_scaling.curvature_radius_at(dist))
        curv_an_total = 0.0 if not np.isfinite(rc_an) or rc_an == 0.0 else (1.0 / rc_an)
        ref_curv_an = _curvature_in_reference(curv_an_total, dist, phase_reference)
        u_w_an = float(np.clip(np.log(w_an / w_scale), -2.5, 2.5))
        u_k_an = float(np.clip((ref_curv_an - ref_curv_mom) * curv_scale, -45.0, 45.0))
        cand_an = np.zeros(4 if fit_center else 2, dtype=np.float64)
        cand_an[0] = u_w_an
        cand_an[1] = u_k_an
        if fit_center:
            cand_an[2] = float(np.clip(-cx_mom / w_scale, -1.9, 1.9))
            cand_an[3] = float(np.clip(-cy_mom / w_scale, -1.9, 1.9))
        x0_candidates.append(cand_an)

    x0 = min(x0_candidates, key=_loss)
    # Guard against noisy moment curvature by scanning local u_k values around x0
    best_x0 = x0.copy()
    best_init_loss = _loss(best_x0)
    for u_k_probe in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0):
        probe = x0.copy()
        probe[1] = float(np.clip(x0[1] + u_k_probe, -12.0, 12.0))
        probe_loss = _loss(probe)
        if probe_loss < best_init_loss:
            best_init_loss = probe_loss
            best_x0 = probe

    bounds = [(-2.5, 2.5), (-12.0, 12.0)]
    if fit_center:
        bounds.extend([(-2.0, 2.0), (-2.0, 2.0)])

    opt_res = minimize(
        _loss,
        best_x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 200},
    )
    best = opt_res.x
    best_fun = float(opt_res.fun) if np.isfinite(opt_res.fun) else best_init_loss

    if not np.isfinite(opt_res.fun) or best_fun > best_init_loss:
        n_dim = len(best_x0)
        simplex = np.tile(best_x0, (n_dim + 1, 1))
        for i in range(n_dim):
            simplex[i + 1, i] = float(
                np.clip(best_x0[i] + 0.05, bounds[i][0], bounds[i][1])
            )
        nm_res = minimize(
            _loss,
            best_x0,
            method="Nelder-Mead",
            bounds=bounds,
            options={
                "initial_simplex": simplex,
                "xatol": 1e-6,
                "fatol": 1e-10,
                "maxiter": 600,
            },
        )
        if np.isfinite(nm_res.fun) and float(nm_res.fun) < best_fun:
            best = nm_res.x
            best_fun = float(nm_res.fun)

    if best_fun >= best_init_loss:
        best = best_x0
        best_fun = best_init_loss
    w_opt = w_scale * float(np.exp(best[0]))
    ref_curv_opt = ref_curv_mom + float(best[1]) / curv_scale
    cx_opt = cx_mom + float(best[2]) * w_scale if fit_center else cx_mom
    cy_opt = cy_mom + float(best[3]) * w_scale if fit_center else cy_mom

    curv_total = _total_curvature_from_reference(ref_curv_opt, dist, phase_reference)
    curv_total, curv_res = _curvature_pair(curv_total, dist, from_residual=False)
    src_w, src_zr, offset, gouy = backpropagate_source_waist(
        w_opt, curv_total, dist, wavelength
    )
    return LGBeamParameters(
        waist=w_opt,
        curvature_inv=curv_total,
        residual_curvature_inv=curv_res,
        curvature_radius=(
            inf if isclose(curv_total, 0.0, abs_tol=1e-18) else 1.0 / curv_total
        ),
        center_x=cx_opt,
        center_y=cy_opt,
        source_waist=src_w,
        source_rayleigh_range=src_zr,
        waist_axial_offset=offset,
        gouy_phase_rad=gouy,
        method=f"optimize:{objective}",
        phase_reference=phase_reference,
        objective_value=float(best_fun),
    )


def _solve_svd_least_squares(
    design_matrix: np.ndarray,
    rhs: np.ndarray,
    *,
    rcond: float,
    tikhonov_reg: float,
) -> np.ndarray:
    u, s, vh = np.linalg.svd(design_matrix, full_matrices=False)
    if len(s) == 0 or s[0] == 0.0:
        return np.zeros((design_matrix.shape[1], *rhs.shape[1:]), dtype=np.complex128)
    cutoff = rcond * s[0]
    if tikhonov_reg > 0.0:
        inv_s = np.where(s > cutoff, s / (np.square(s) + tikhonov_reg), 0.0)
    else:
        inv_s = np.where(s > cutoff, 1.0 / s, 0.0)
    return (
        vh.conj().T @ (inv_s[:, None] * (u.conj().T @ rhs))
        if rhs.ndim == 2
        else vh.conj().T @ (inv_s * (u.conj().T @ rhs))
    )


def decompose_lg_modes(
    grid: DetectorGrid,
    electric_field: np.ndarray,
    omega: float,
    *,
    beam_params: LGBeamParameters | None = None,
    distance: float | None = None,
    p_max: int = 8,
    l_max: int = 6,
    target_p: int = 0,
    target_l: int = 0,
    fit_method: FitMethod = "optimize",
    fit_objective: FitObjective = "m2",
    fit_center: bool = False,
    projection_method: ProjectionMethod = "projection",
    phase_reference: PhaseReference = "spherical-subtracted",
    rcond: float = 1e-10,
    tikhonov_reg: float = 0.0,
    analytical_scaling: ParaxialScalingResult | None = None,
) -> LGModeDecomposition:
    """Decomposes the local transverse complex detector field into an orthonormal
    circular Laguerre-Gauss basis over ``(p, l) in [0, p_max] x [-l_max, l_max]``.
    """
    if omega <= 0.0:
        raise ValueError(f"omega must be positive, got {omega}")
    if p_max < 0 or l_max < 0:
        raise ValueError(f"p_max and l_max must be >= 0, got ({p_max}, {l_max})")
    if projection_method not in ("projection", "least-squares"):
        raise ValueError(
            f"Unknown projection_method '{projection_method}'. Expected 'projection' or 'least-squares'."
        )

    dist = _resolve_detector_distance(grid, distance)
    wave_number = float(omega) / c
    wavelength = (2.0 * pi) / wave_number
    e_2d = _extract_electric_field_2d(grid, electric_field)
    e_perp = e_2d[..., :2]
    e_z = e_2d[..., 2]

    if beam_params is None:
        resolved_params = fit_lg_basis_parameters(
            grid,
            e_2d,
            omega,
            distance=dist,
            p_max=p_max,
            l_max=l_max,
            target_p=target_p,
            target_l=target_l,
            method=fit_method,
            objective=fit_objective,
            fit_center=fit_center,
            phase_reference=phase_reference,
            analytical_scaling=analytical_scaling,
        )
    else:
        resolved_params = beam_params

    effective_phase_ref = resolved_params.phase_reference
    ref_curvature_inv = _curvature_in_reference(
        resolved_params.curvature_inv, dist, effective_phase_ref
    )

    x = grid.local_coords_2d[..., 0]
    y = grid.local_coords_2d[..., 1]
    wa = grid.area_weights_2d
    e_ref = _apply_phase_reference(
        e_perp, x, y, dist, wave_number, effective_phase_ref, inverse=False
    )

    power_x_abs = float(np.sum(wa * np.square(np.abs(e_perp[..., 0]))))
    power_y_abs = float(np.sum(wa * np.square(np.abs(e_perp[..., 1]))))
    power_z_abs = float(np.sum(wa * np.square(np.abs(e_z))))
    total_perp_power = power_x_abs + power_y_abs
    total_3d_power = total_perp_power + power_z_abs
    if total_perp_power <= 0.0:
        raise ValueError(
            "Transverse electric field has zero power on detector; cannot decompose."
        )

    p_values = np.arange(0, p_max + 1, dtype=np.int64)
    l_values = np.arange(-l_max, l_max + 1, dtype=np.int64)
    n_p = len(p_values)
    n_l = len(l_values)

    coeffs_x = np.zeros((n_p, n_l), dtype=np.complex128)
    coeffs_y = np.zeros((n_p, n_l), dtype=np.complex128)

    use_polar_fast = _is_centered_uniform_polar(
        grid, resolved_params.center_x, resolved_params.center_y
    )
    if use_polar_fast:
        n_phi = grid.grid_shape[1]
        max_safe_l = (n_phi - 1) // 2
        if l_max > max_safe_l:
            use_polar_fast = False

    if use_polar_fast:
        n_phi = grid.grid_shape[1]
        radii_1d, radial_weights_1d = _polar_1d_radial_grid(grid)
        r_sq_1d = np.square(radii_1d)
        curv_1d = np.exp(0.5j * wave_number * ref_curvature_inv * r_sq_1d)
        fft_x = np.fft.fft(e_ref[..., 0], axis=1) / n_phi
        fft_y = np.fft.fft(e_ref[..., 1], axis=1) / n_phi

        rad_by_abs_l = {
            abs_l: np.column_stack(
                [
                    eval_lg_radial_basis(radii_1d, resolved_params.waist, p, abs_l)
                    for p in range(n_p)
                ]
            )
            for abs_l in range(l_max + 1)
        }

        if projection_method == "projection":
            weight_factor = sqrt(2.0 * pi) * radial_weights_1d * np.conjugate(curv_1d)
            for idx_l, ell in enumerate(l_values):
                col = int(ell % n_phi)
                rad_mat = rad_by_abs_l[abs(int(ell))]
                coeffs_x[:, idx_l] = rad_mat.T @ (weight_factor * fft_x[:, col])
                coeffs_y[:, idx_l] = rad_mat.T @ (weight_factor * fft_y[:, col])
        else:
            sqrt_wr = np.sqrt(radial_weights_1d)
            rhs_scale = sqrt(2.0 * pi) * sqrt_wr * np.conjugate(curv_1d)
            for idx_l, ell in enumerate(l_values):
                col = int(ell % n_phi)
                design = sqrt_wr[:, None] * rad_by_abs_l[abs(int(ell))]
                rhs = np.column_stack(
                    (rhs_scale * fft_x[:, col], rhs_scale * fft_y[:, col])
                )
                sol = _solve_svd_least_squares(
                    design, rhs, rcond=rcond, tikhonov_reg=tikhonov_reg
                )
                coeffs_x[:, idx_l] = sol[:, 0]
                coeffs_y[:, idx_l] = sol[:, 1]

        # Reconstruct cleanly on the polar grid in the original phase frame.
        rec_fft_x = np.zeros((len(radii_1d), n_phi), dtype=np.complex128)
        rec_fft_y = np.zeros((len(radii_1d), n_phi), dtype=np.complex128)
        for idx_l, ell in enumerate(l_values):
            col = int(ell % n_phi)
            rad_mat = rad_by_abs_l[abs(int(ell))]
            mode_r_x = (
                (rad_mat @ coeffs_x[:, idx_l]) * curv_1d * (n_phi / sqrt(2.0 * pi))
            )
            mode_r_y = (
                (rad_mat @ coeffs_y[:, idx_l]) * curv_1d * (n_phi / sqrt(2.0 * pi))
            )
            rec_fft_x[:, col] = mode_r_x
            rec_fft_y[:, col] = mode_r_y
        rec_ref = np.stack(
            (np.fft.ifft(rec_fft_x, axis=1), np.fft.ifft(rec_fft_y, axis=1)), axis=-1
        )
    else:
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        wa_flat = wa.reshape(-1)
        psi = _evaluate_basis_matrix_2d(
            x_flat,
            y_flat,
            resolved_params.waist,
            p_max,
            l_max,
            wave_number=wave_number,
            curvature_inv=ref_curvature_inv,
            center_x=resolved_params.center_x,
            center_y=resolved_params.center_y,
        )
        e_flat = e_ref.reshape(-1, 2)
        if projection_method == "projection":
            coeffs_flat = psi.conj().T @ (wa_flat[:, None] * e_flat)
        else:
            sqrt_wa = np.sqrt(wa_flat)
            coeffs_flat = _solve_svd_least_squares(
                sqrt_wa[:, None] * psi,
                sqrt_wa[:, None] * e_flat,
                rcond=rcond,
                tikhonov_reg=tikhonov_reg,
            )
        coeffs_x = coeffs_flat[:, 0].reshape(n_p, n_l)
        coeffs_y = coeffs_flat[:, 1].reshape(n_p, n_l)
        rec_flat = psi @ coeffs_flat
        rec_ref = rec_flat.reshape(*grid.grid_shape, 2)

    rec_perp = _apply_phase_reference(
        rec_ref, x, y, dist, wave_number, effective_phase_ref, inverse=True
    )
    rec_3d = np.zeros((*grid.grid_shape, 3), dtype=np.complex128)
    rec_3d[..., :2] = rec_perp

    coeffs_plus = (coeffs_x - 1j * coeffs_y) / sqrt(2.0)
    coeffs_minus = (coeffs_x + 1j * coeffs_y) / sqrt(2.0)

    e_plus_grid = (e_perp[..., 0] - 1j * e_perp[..., 1]) / sqrt(2.0)
    e_minus_grid = (e_perp[..., 0] + 1j * e_perp[..., 1]) / sqrt(2.0)
    power_plus_abs = float(np.sum(wa * np.square(np.abs(e_plus_grid))))
    power_minus_abs = float(np.sum(wa * np.square(np.abs(e_minus_grid))))

    raw_power_x = np.square(np.abs(coeffs_x))
    raw_power_y = np.square(np.abs(coeffs_y))
    raw_power_plus = np.square(np.abs(coeffs_plus))
    raw_power_minus = np.square(np.abs(coeffs_minus))
    raw_power_total = raw_power_x + raw_power_y

    rec_grid_power = float(np.sum(wa * np.sum(np.square(np.abs(rec_perp)), axis=-1)))
    modal_sum_power = float(np.sum(raw_power_total))
    power_norm = (
        modal_sum_power
        if (projection_method == "least-squares" and modal_sum_power > 0.0)
        else total_perp_power
    )

    power_fraction_x = raw_power_x / power_norm
    power_fraction_y = raw_power_y / power_norm
    power_fraction_plus = raw_power_plus / power_norm
    power_fraction_minus = raw_power_minus / power_norm
    power_fraction_total = raw_power_total / power_norm

    captured_power_fraction = float(
        rec_grid_power / total_perp_power
        if projection_method == "least-squares"
        else modal_sum_power / total_perp_power
    )

    diff_perp = e_perp - rec_perp
    diff_norm = sqrt(
        max(0.0, float(np.sum(wa * np.sum(np.square(np.abs(diff_perp)), axis=-1))))
    )
    complex_l2_residual = float(diff_norm / sqrt(total_perp_power))

    amp_diff = np.sqrt(np.sum(np.square(np.abs(e_perp)), axis=-1)) - np.sqrt(
        np.sum(np.square(np.abs(rec_perp)), axis=-1)
    )
    amp_diff_norm = sqrt(max(0.0, float(np.sum(wa * np.square(amp_diff)))))
    amplitude_l2_residual = float(amp_diff_norm / sqrt(total_perp_power))

    order_grid = 2.0 * p_values[:, None] + np.abs(l_values)[None, :] + 1.0
    norm_for_stats = float(np.sum(power_fraction_total))
    if norm_for_stats > 0.0:
        m2_modal = float(np.sum(order_grid * power_fraction_total) / norm_for_stats)
        oam_per_photon_lg = float(
            np.sum(l_values[None, :] * power_fraction_total) / norm_for_stats
        )
    else:
        m2_modal = 0.0
        oam_per_photon_lg = 0.0

    azimuthal_power_modal = np.sum(power_fraction_total, axis=0)
    _, azimuthal_power_basis_independent = compute_azimuthal_oam_spectrum(
        grid,
        e_2d,
        omega,
        l_max=l_max,
        center_x=resolved_params.center_x,
        center_y=resolved_params.center_y,
        distance=dist,
    )

    flat_idx_sorted = np.argsort(power_fraction_total.ravel())[::-1]
    dom_p_idx, dom_l_idx = np.unravel_index(
        int(flat_idx_sorted[0]), power_fraction_total.shape
    )
    dominant_mode = (int(p_values[dom_p_idx]), int(l_values[dom_l_idx]))
    dominant_mode_power = float(power_fraction_total[dom_p_idx, dom_l_idx])

    top_records: list[LGModeRecord] = []
    for flat_idx in flat_idx_sorted[:15]:
        pi_idx, li_idx = np.unravel_index(int(flat_idx), power_fraction_total.shape)
        pwr = float(power_fraction_total[pi_idx, li_idx])
        if pwr < 1e-6 and len(top_records) >= 5:
            break
        top_records.append(
            LGModeRecord(
                p=int(p_values[pi_idx]),
                l=int(l_values[li_idx]),
                power_total=pwr,
                power_x=float(power_fraction_x[pi_idx, li_idx]),
                power_y=float(power_fraction_y[pi_idx, li_idx]),
                power_plus=float(power_fraction_plus[pi_idx, li_idx]),
                power_minus=float(power_fraction_minus[pi_idx, li_idx]),
            )
        )

    _, gram_err, gram_cond = compute_basis_gram_matrix(
        grid,
        resolved_params.waist,
        p_max,
        l_max,
        center_x=resolved_params.center_x,
        center_y=resolved_params.center_y,
    )

    return LGModeDecomposition(
        p_values=p_values,
        l_values=l_values,
        beam_params=resolved_params,
        omega=float(omega),
        wavelength=float(wavelength),
        detector_distance=float(dist),
        projection_method=projection_method,
        phase_reference=effective_phase_ref,
        coeffs_x=coeffs_x,
        coeffs_y=coeffs_y,
        coeffs_plus=coeffs_plus,
        coeffs_minus=coeffs_minus,
        power_fraction_total=power_fraction_total,
        power_fraction_x=power_fraction_x,
        power_fraction_y=power_fraction_y,
        power_fraction_plus=power_fraction_plus,
        power_fraction_minus=power_fraction_minus,
        azimuthal_power_basis_independent=azimuthal_power_basis_independent,
        azimuthal_power_modal=azimuthal_power_modal,
        power_x_fraction=float(power_x_abs / total_perp_power),
        power_y_fraction=float(power_y_abs / total_perp_power),
        power_plus_fraction=float(power_plus_abs / total_perp_power),
        power_minus_fraction=float(power_minus_abs / total_perp_power),
        longitudinal_power_fraction=float(power_z_abs / total_3d_power)
        if total_3d_power > 0.0
        else 0.0,
        captured_power_fraction=captured_power_fraction,
        complex_l2_residual=complex_l2_residual,
        amplitude_l2_residual=amplitude_l2_residual,
        m2_modal=m2_modal,
        oam_per_photon_lg=oam_per_photon_lg,
        dominant_mode=dominant_mode,
        dominant_mode_power=dominant_mode_power,
        top_modes=tuple(top_records),
        gram_max_error=gram_err,
        gram_condition_number=gram_cond,
        reconstructed_field_2d=rec_3d,
    )


def verify_lg_hypothesis(
    grid: DetectorGrid,
    electric_field: np.ndarray,
    omega: float,
    *,
    dL_z: np.ndarray | None = None,
    target_p: int = 0,
    target_l: int = 0,
    analytical_scaling: ParaxialScalingResult | None = None,
    decomposition: LGModeDecomposition | None = None,
    **decompose_kwargs: Any,
) -> LGHypothesisReport:
    """Computes and scores the single-plane LG hypothesis checks:
    1. Basis-independent azimuthal OAM concentration at ``target_l`` (+-2 sidebands).
    2. Low-order modal sparsity & complex L2 reconstruction residual.
    3. Consistency of fitted waist / curvature / back-propagated source waist with analytical paraxial theory.
    4. Cross-consistency between modal ``<l>_LG`` and direct spatial ``compute_oam_per_photon``.
    """
    e_2d = _extract_electric_field_2d(grid, electric_field)
    if decomposition is None:
        decomp = decompose_lg_modes(
            grid,
            e_2d,
            omega,
            target_p=target_p,
            target_l=target_l,
            analytical_scaling=analytical_scaling,
            **decompose_kwargs,
        )
    else:
        decomp = decomposition

    l_list = decomp.l_values.tolist()
    p_list = decomp.p_values.tolist()

    def _azim_power(ell: int) -> float:
        if ell in l_list:
            return float(decomp.azimuthal_power_basis_independent[l_list.index(ell)])
        return 0.0

    azimuthal_purity = _azim_power(target_l)
    sideband_pm2 = _azim_power(target_l - 2) + _azim_power(target_l + 2)

    if target_p in p_list and target_l in l_list:
        target_purity = float(
            decomp.power_fraction_total[p_list.index(target_p), l_list.index(target_l)]
        )
    else:
        target_purity = 0.0

    sorted_powers = np.sort(decomp.power_fraction_total.ravel())[::-1]
    top3_power = float(np.sum(sorted_powers[:3]))
    top5_power = float(np.sum(sorted_powers[:5]))
    m2_ideal = float(2 * target_p + abs(target_l) + 1)

    if analytical_scaling is not None:
        dist = decomp.detector_distance
        an_w = float(analytical_scaling.beam_radius_at(dist))
        an_rc = float(analytical_scaling.curvature_radius_at(dist))
        an_curv = 0.0 if not np.isfinite(an_rc) or an_rc == 0.0 else (1.0 / an_rc)
        an_src_w = float(analytical_scaling.waist_0)
        an_zr = float(analytical_scaling.rayleigh_range_1)

        waist_rel_err = float(abs(decomp.beam_params.waist - an_w) / an_w)
        src_waist_rel_err = float(
            abs(decomp.beam_params.source_waist - an_src_w) / an_src_w
        )
        curv_rel_err = (
            float(abs(decomp.beam_params.curvature_inv - an_curv) / abs(an_curv))
            if abs(an_curv) > 0.0
            else float(abs(decomp.beam_params.curvature_inv))
        )
        waist_offset_zr = (
            float(abs(decomp.beam_params.waist_axial_offset) / an_zr)
            if an_zr > 0.0
            else 0.0
        )
    else:
        an_w = None
        an_curv = None
        an_src_w = None
        waist_rel_err = None
        src_waist_rel_err = None
        curv_rel_err = None
        waist_offset_zr = None

    if dL_z is None:
        dlz_arr = compute_detector_oam_spectral_density(grid, e_2d, omega)
    else:
        dlz_arr = np.asarray(dL_z)

    oam_direct_lab = compute_oam_per_photon(
        grid.local_coords_2d,
        e_2d,
        dlz_arr,
        omega,
        propagation_sign=1,
        area_weights=grid.area_weights_2d,
    )
    oam_discrepancy = float(abs(decomp.oam_per_photon_lg - oam_direct_lab))

    azim_ok = azimuthal_purity >= 0.85
    sparsity_ok = top5_power >= 0.85 and decomp.complex_l2_residual <= 0.25
    oam_ok = oam_discrepancy <= 0.1
    params_ok: bool | None = (
        None
        if (waist_rel_err is None or src_waist_rel_err is None)
        else bool(waist_rel_err <= 0.2 and src_waist_rel_err <= 0.25)
    )

    checks: dict[str, bool | None] = {
        "azimuthal_purity": azim_ok,
        "modal_sparsity_and_residual": sparsity_ok,
        "parameter_consistency": params_ok,
        "oam_cross_consistency": oam_ok,
    }

    if target_purity >= 0.85 and decomp.complex_l2_residual <= 0.2:
        classification: Literal[
            "clean_single_mode",
            "clean_radial_superposition",
            "clean_multimode_superposition",
            "distorted_or_noisy",
        ] = "clean_single_mode"
    elif azim_ok and sparsity_ok:
        classification = "clean_radial_superposition"
    elif sparsity_ok and oam_ok:
        classification = "clean_multimode_superposition"
    else:
        classification = "distorted_or_noisy"

    return LGHypothesisReport(
        decomposition=decomp,
        target_p=int(target_p),
        target_l=int(target_l),
        azimuthal_purity_target_l=azimuthal_purity,
        sideband_pm2_power=sideband_pm2,
        target_mode_purity=target_purity,
        top3_cumulative_power=top3_power,
        top5_cumulative_power=top5_power,
        m2_ideal=m2_ideal,
        analytical_waist=an_w,
        analytical_curvature_inv=an_curv,
        analytical_source_waist=an_src_w,
        waist_rel_error=waist_rel_err,
        source_waist_rel_error=src_waist_rel_err,
        curvature_rel_error=curv_rel_err,
        waist_offset_in_rayleighs=waist_offset_zr,
        oam_per_photon_direct_lab=float(oam_direct_lab),
        oam_discrepancy=oam_discrepancy,
        checks=checks,
        classification=classification,
    )


def verify_multiplane_gouy_invariance(
    decompositions: Sequence[LGModeDecomposition],
    *,
    min_mode_power: float = 1e-3,
    power_drift_tol: float = 0.05,
    gouy_phase_tol_rad: float = 0.15,
    independent_source_waists: Sequence[float] | None = None,
) -> MultiPlaneGouyReport:
    """Verifies across two or more axial detector planes that:
    1. Modal power distributions ``P_{p,l}(z)`` remain invariant under propagation.
    2. Back-propagated source waists agree across planes.
    3. Relative inter-modal phases advance by ``-(N_a - N_b) * (psi_G(z_k) - psi_G(z_1))``.
    """
    if len(decompositions) < 2:
        raise ValueError(
            f"At least 2 plane decompositions are required, got {len(decompositions)}"
        )

    if independent_source_waists is not None:
        if len(independent_source_waists) != len(decompositions):
            raise ValueError(
                "independent_source_waists length must match decompositions length."
            )
        paired = sorted(
            zip(decompositions, independent_source_waists, strict=True),
            key=lambda item: item[0].detector_distance,
        )
        ordered = [item[0] for item in paired]
        source_waists = np.array([float(item[1]) for item in paired], dtype=np.float64)
    else:
        ordered = sorted(decompositions, key=lambda d: d.detector_distance)
        source_waists = np.array(
            [d.beam_params.source_waist for d in ordered], dtype=np.float64
        )
    p0_vals = ordered[0].p_values
    l0_vals = ordered[0].l_values
    for d in ordered[1:]:
        if not np.array_equal(d.p_values, p0_vals) or not np.array_equal(
            d.l_values, l0_vals
        ):
            raise ValueError(
                "All decompositions in multiplane comparison must share identical (p_values, l_values)."
            )

    distances = np.array([d.detector_distance for d in ordered], dtype=np.float64)
    waists = np.array([d.beam_params.waist for d in ordered], dtype=np.float64)
    rayleigh_ranges = np.array(
        [d.beam_params.source_rayleigh_range for d in ordered], dtype=np.float64
    )
    gouy_phases = np.array(
        [d.beam_params.gouy_phase_rad for d in ordered], dtype=np.float64
    )

    mean_src_w = float(np.mean(source_waists))
    source_waist_rel_spread = (
        float((np.max(source_waists) - np.min(source_waists)) / mean_src_w)
        if mean_src_w > 0.0
        else 0.0
    )

    power_stack = np.stack([d.power_fraction_total for d in ordered], axis=0)
    ref_powers = power_stack[0]
    drifts = np.abs(power_stack[1:] - ref_powers[None, :, :])
    max_modal_power_drift = float(np.max(drifts))
    l1_modal_power_drift = float(np.max(np.sum(drifts, axis=(1, 2))))

    mean_powers = np.mean(power_stack, axis=0)
    top_flat = np.argsort(mean_powers.ravel())[::-1]
    tracked_idx = [
        np.unravel_index(int(idx), mean_powers.shape)
        for idx in top_flat[:6]
        if mean_powers.ravel()[idx] >= 1e-4 or idx == top_flat[0]
    ]
    tracked_modes = tuple(
        (int(p0_vals[pi]), int(l0_vals[li])) for pi, li in tracked_idx
    )
    top_mode_powers_by_plane = np.column_stack(
        [power_stack[:, pi, li] for pi, li in tracked_idx]
    )

    # Select dominant Cartesian transverse channel for coherent inter-modal phase checks.
    if ordered[0].power_x_fraction >= ordered[0].power_y_fraction:
        channel_name = "x"
        coeff_stack = np.stack([d.coeffs_x for d in ordered], axis=0)
        channel_power_stack = np.stack([d.power_fraction_x for d in ordered], axis=0)
    else:
        channel_name = "y"
        coeff_stack = np.stack([d.coeffs_y for d in ordered], axis=0)
        channel_power_stack = np.stack([d.power_fraction_y for d in ordered], axis=0)

    min_powers_across_planes = np.min(channel_power_stack, axis=0)
    populated = [
        (int(pi), int(li), int(p0_vals[pi]), int(l0_vals[li]))
        for pi in range(len(p0_vals))
        for li in range(len(l0_vals))
        if min_powers_across_planes[pi, li] >= min_mode_power
    ]
    populated.sort(
        key=lambda item: float(min_powers_across_planes[item[0], item[1]]), reverse=True
    )

    pair_checks: list[GouyPhasePairCheck] = []
    if len(populated) >= 2:
        anchor = populated[0]
        order_a = 2 * anchor[2] + abs(anchor[3]) + 1
        for candidate in populated[1:]:
            order_b = 2 * candidate[2] + abs(candidate[3]) + 1
            delta_order = order_a - order_b
            if delta_order == 0:
                continue
            for k in range(1, len(ordered)):
                rel_1 = coeff_stack[0, anchor[0], anchor[1]] * np.conjugate(
                    coeff_stack[0, candidate[0], candidate[1]]
                )
                rel_k = coeff_stack[k, anchor[0], anchor[1]] * np.conjugate(
                    coeff_stack[k, candidate[0], candidate[1]]
                )
                if abs(rel_1) == 0.0 or abs(rel_k) == 0.0:
                    continue
                meas_diff = _wrap_angle(float(np.angle(rel_k * np.conjugate(rel_1))))
                pred_diff = _wrap_angle(
                    -float(delta_order) * float(gouy_phases[k] - gouy_phases[0])
                )
                err = abs(_wrap_angle(meas_diff - pred_diff))
                pair_checks.append(
                    GouyPhasePairCheck(
                        plane_index=k,
                        distance_1=float(distances[0]),
                        distance_2=float(distances[k]),
                        channel=channel_name,
                        mode_a=(anchor[2], anchor[3]),
                        mode_b=(candidate[2], candidate[3]),
                        delta_order=delta_order,
                        measured_phase_diff_rad=meas_diff,
                        predicted_phase_diff_rad=pred_diff,
                        phase_error_rad=float(err),
                        passed=bool(err <= gouy_phase_tol_rad),
                    )
                )

    gouy_applicable = len(pair_checks) > 0
    max_gouy_err = (
        float(max(chk.phase_error_rad for chk in pair_checks))
        if gouy_applicable
        else None
    )
    invariance_passed = max_modal_power_drift <= power_drift_tol and (
        not gouy_applicable
        or (max_gouy_err is not None and max_gouy_err <= gouy_phase_tol_rad)
    )

    return MultiPlaneGouyReport(
        distances=distances,
        waists=waists,
        source_waists=source_waists,
        rayleigh_ranges=rayleigh_ranges,
        gouy_phases_rad=gouy_phases,
        source_waist_rel_spread=source_waist_rel_spread,
        max_modal_power_drift=max_modal_power_drift,
        l1_modal_power_drift=l1_modal_power_drift,
        tracked_modes=tracked_modes,
        top_mode_powers_by_plane=top_mode_powers_by_plane,
        gouy_test_applicable=gouy_applicable,
        gouy_pair_checks=tuple(pair_checks),
        max_gouy_phase_error_rad=max_gouy_err,
        invariance_passed=bool(invariance_passed),
    )


def format_lg_analysis_report(
    report: LGHypothesisReport,
    multiplane: MultiPlaneGouyReport | None = None,
) -> str:
    """Formats a human-readable summary of LG mode decomposition & hypothesis checks."""
    d = report.decomposition
    bp = d.beam_params
    lines = [
        f"LG Mode Decomposition ({d.projection_method}, phase={d.phase_reference}, fit={bp.method}):",
        (
            f"  Classification       : {report.classification} "
            f"(target LG({report.target_p}, {report.target_l}) = {report.target_mode_purity * 100:.2f}%, "
            f"dominant LG({d.dominant_mode[0]}, {d.dominant_mode[1]}) = {d.dominant_mode_power * 100:.2f}%)"
        ),
        (
            f"  Azimuthal OAM        : P(l={report.target_l}) = {report.azimuthal_purity_target_l * 100:.2f}%, "
            f"P(l+-2) = {report.sideband_pm2_power * 100:.2f}%"
        ),
        (
            f"  Sparsity & Residual  : top3={report.top3_cumulative_power * 100:.2f}%, "
            f"top5={report.top5_cumulative_power * 100:.2f}%, "
            f"captured={d.captured_power_fraction * 100:.2f}%, "
            f"complex_L2_err={d.complex_l2_residual:.4e}, M2_modal={d.m2_modal:.3f} (ideal {report.m2_ideal:.1f})"
        ),
        (
            f"  Fitted Basis         : w_det={bp.waist / d.wavelength:.2f} lambda_1, "
            f"w0_rec={bp.source_waist / d.wavelength:.2f} lambda_1, "
            f"z_waist_offset={bp.waist_axial_offset / max(bp.source_rayleigh_range, 1e-30):.3f} z_R1, "
            f"1/R_c={bp.curvature_inv:.4e}, center=({bp.center_x:.2f}, {bp.center_y:.2f})"
        ),
        (
            f"  OAM Cross-Check      : <l>_LG={d.oam_per_photon_lg:.4f}, "
            f"<l>_direct_lab={report.oam_per_photon_direct_lab:.4f}, "
            f"diff={report.oam_discrepancy:.4e}"
        ),
        (
            f"  Polarization Split   : P_x={d.power_x_fraction * 100:.1f}%, P_y={d.power_y_fraction * 100:.1f}%, "
            f"P_+={d.power_plus_fraction * 100:.1f}%, P_-={d.power_minus_fraction * 100:.1f}%, "
            f"P_z={d.longitudinal_power_fraction * 100:.2e}%"
        ),
        (
            f"  Gram Orthonormality  : ||G - I||_inf={d.gram_max_error:.3e}, cond(G)={d.gram_condition_number:.3f}"
        ),
    ]
    if report.analytical_waist is not None and report.waist_rel_error is not None:
        lines.append(
            f"  Analytical Match     : w_det err={report.waist_rel_error * 100:.2f}%, "
            f"w0_rec err={(report.source_waist_rel_error or 0.0) * 100:.2f}%, "
            f"1/R_c err={(report.curvature_rel_error or 0.0) * 100:.2f}%"
        )
    if d.top_modes:
        top_str = ", ".join(
            f"({m.p},{m.l}): {m.power_total * 100:.2f}%" for m in d.top_modes[:6]
        )
        lines.append(f"  Top Modes (p,l)      : {top_str}")

    if multiplane is not None:
        gouy_msg = (
            f"max_phase_err={multiplane.max_gouy_phase_error_rad:.4f} rad"
            if multiplane.gouy_test_applicable
            and multiplane.max_gouy_phase_error_rad is not None
            else "single-mode (no inter-modal beat)"
        )
        lines.append(
            f"Multi-Plane Invariance : passed={multiplane.invariance_passed}, "
            f"max_power_drift={multiplane.max_modal_power_drift * 100:.2f}%, "
            f"w0_rec_spread={multiplane.source_waist_rel_spread * 100:.2f}%, "
            f"{gouy_msg}"
        )
    return "\n".join(lines)


def _rebuild_detector_grid_from_store(
    store: RunStore, cfg: Any, det_data: dict[str, np.ndarray]
) -> DetectorGrid:
    local_coords = np.asarray(det_data["local_coords_2d"], dtype=np.float64)
    area_weights = np.asarray(det_data["area_weights_2d"], dtype=np.float64)
    lab_positions = np.asarray(det_data["lab_positions"], dtype=np.float64).reshape(
        -1, 3
    )
    normal_lab = np.asarray(det_data["normal_lab"], dtype=np.float64)
    normal_local = np.asarray(det_data["normal_local"], dtype=np.float64)

    geom: DiskDetector | RectDetector | None = None
    for obs in cfg.observables:
        if (
            isinstance(obs, Detector2D)
            and isinstance(obs.placement, FixedPlacement)
            and isinstance(obs.placement.geometry, (DiskDetector, RectDetector))
        ):
            geom = obs.placement.geometry
            break

    if geom is None:
        x = local_coords[..., 0]
        y = local_coords[..., 1]
        r = np.hypot(x, y)
        if not np.allclose(x[:, :1], x) and np.allclose(r[:, :1], r):
            geom = DiskDetector(
                radius=float(np.max(r)),
                num_radial=local_coords.shape[0],
                num_azimuthal=local_coords.shape[1],
            )
        else:
            geom = RectDetector(
                width=float(np.max(x) - np.min(x)),
                height=float(np.max(y) - np.min(y)),
                grid_size_x=local_coords.shape[0],
                grid_size_y=local_coords.shape[1],
            )

    _ = store
    return DetectorGrid(
        parameters=geom,
        lab_positions_flat=lab_positions,
        local_coords_2d=local_coords,
        area_weights_2d=area_weights,
        normal_lab=normal_lab,
        normal_local=normal_local,
    )


def analyze_run_lg_modes(
    store: RunStore,
    *,
    p_max: int = 8,
    l_max: int = 6,
    fit_method: FitMethod = "optimize",
    fit_objective: FitObjective = "m2",
    fit_center: bool = False,
    projection_method: ProjectionMethod = "projection",
    phase_reference: PhaseReference = "spherical-subtracted",
    rcond: float = 1e-10,
    tikhonov_reg: float = 0.0,
    save: bool = True,
) -> LGHypothesisReport:
    """Loads ``detector_2d`` from a ``RunStore``, runs circular LG decomposition
    and quantitative hypothesis verification, and optionally saves
    ``summaries/lg_decomposition.json`` and ``observables/lg_modes.npz``.
    """
    if not store.has_observable("detector_2d"):
        raise FileNotFoundError(
            f"Run '{store.root}' does not contain observable 'detector_2d'."
        )

    raw = store.load_config()
    cfg = from_json_compatible(raw["config"])
    kin = from_json_compatible(raw["kinematics"])
    det_data = store.load_observable("detector_2d")

    grid = _rebuild_detector_grid_from_store(store, cfg, det_data)
    electric_field = np.asarray(det_data["electric_field"], dtype=np.complex128)
    dL_z = np.asarray(det_data["dL_z"]) if "dL_z" in det_data else None
    omega = float(det_data["frequency"])

    primary = cfg.fields.primary_pulse()
    beam = primary.beam
    if isinstance(beam, LaguerreGaussBeam):
        target_p = int(beam.radial_index)
        target_l = int(beam.azimuthal_index)
    else:
        target_p = 0
        target_l = 0

    analytical_scaling: ParaxialScalingResult | None = None
    if isinstance(beam, (LaguerreGaussBeam, GaussianBeam)):
        analytical_scaling = compute_paraxial_scaling(
            beam,
            kin.gamma,
            incidence_angle=primary.incidence_angle,
        )

    eff_l_max = max(l_max, abs(target_l) + 2)
    if grid.is_polar:
        max_safe_l = (grid.grid_shape[1] - 1) // 2
        if eff_l_max > max_safe_l:
            eff_l_max = max(abs(target_l), max_safe_l)

    report = verify_lg_hypothesis(
        grid,
        electric_field,
        omega,
        dL_z=dL_z,
        target_p=target_p,
        target_l=target_l,
        analytical_scaling=analytical_scaling,
        p_max=max(p_max, target_p + 2),
        l_max=eff_l_max,
        fit_method=fit_method,
        fit_objective=fit_objective,
        fit_center=fit_center,
        projection_method=projection_method,
        phase_reference=phase_reference,
        rcond=rcond,
        tikhonov_reg=tikhonov_reg,
    )

    if save:
        store.save_summary("lg_decomposition", report.to_summary_dict())
        decomp = report.decomposition
        store.save_observable(
            "lg_modes",
            p_values=decomp.p_values,
            l_values=decomp.l_values,
            coeffs_x=decomp.coeffs_x,
            coeffs_y=decomp.coeffs_y,
            coeffs_plus=decomp.coeffs_plus,
            coeffs_minus=decomp.coeffs_minus,
            power_fraction_total=decomp.power_fraction_total,
            power_fraction_x=decomp.power_fraction_x,
            power_fraction_y=decomp.power_fraction_y,
            power_fraction_plus=decomp.power_fraction_plus,
            power_fraction_minus=decomp.power_fraction_minus,
            azimuthal_power_basis_independent=decomp.azimuthal_power_basis_independent,
            azimuthal_power_modal=decomp.azimuthal_power_modal,
            reconstructed_field_2d=decomp.reconstructed_field_2d,
            omega=np.asarray(decomp.omega, dtype=np.float64),
            detector_distance=np.asarray(decomp.detector_distance, dtype=np.float64),
            fitted_waist=np.asarray(decomp.beam_params.waist, dtype=np.float64),
            fitted_curvature_inv=np.asarray(
                decomp.beam_params.curvature_inv, dtype=np.float64
            ),
            source_waist=np.asarray(decomp.beam_params.source_waist, dtype=np.float64),
        )

    return report


def compare_runs_multiplane_lg_modes(
    run_dirs: Sequence[Path | RunStore],
    *,
    save_to: RunStore | None = None,
    save_individual: bool = True,
    shared_basis: bool = True,
    **analyze_kwargs: Any,
) -> tuple[list[LGHypothesisReport], MultiPlaneGouyReport]:
    """Runs LG mode decomposition on two or more saved runs at different axial
    distances and checks modal-power and Gouy-phase propagation invariance.
    """
    if len(run_dirs) < 2:
        raise ValueError(
            f"Need at least 2 run directories for multi-plane comparison, got {len(run_dirs)}"
        )

    stores: list[RunStore] = [
        entry if isinstance(entry, RunStore) else RunStore.open(Path(entry))
        for entry in run_dirs
    ]
    reports: list[LGHypothesisReport] = [
        analyze_run_lg_modes(store, save=save_individual, **analyze_kwargs)
        for store in stores
    ]

    independent_w0s = [r.decomposition.beam_params.source_waist for r in reports]
    fit_method = analyze_kwargs.get("fit_method", "optimize")

    if shared_basis and fit_method != "analytical":
        w0_shared = float(np.mean(independent_w0s))
        z_waist_shared = float(
            np.mean([r.decomposition.beam_params.waist_axial_offset for r in reports])
        )
        cx_shared = float(
            np.mean([r.decomposition.beam_params.center_x for r in reports])
        )
        cy_shared = float(
            np.mean([r.decomposition.beam_params.center_y for r in reports])
        )
        shared_decomps: list[LGModeDecomposition] = []
        for store, rep in zip(stores, reports, strict=True):
            raw = store.load_config()
            cfg = from_json_compatible(raw["config"])
            det_data = store.load_observable("detector_2d")
            grid = _rebuild_detector_grid_from_store(store, cfg, det_data)
            electric_field = np.asarray(det_data["electric_field"], dtype=np.complex128)
            d_rep = rep.decomposition
            dist = d_rep.detector_distance
            lambda_1 = d_rep.wavelength
            z_r_shared = (pi * w0_shared**2) / lambda_1
            z_prop = dist - z_waist_shared
            w_k = w0_shared * sqrt(1.0 + (z_prop / z_r_shared) ** 2)
            curv_inv_k = z_prop / (z_prop**2 + z_r_shared**2)
            curv_total, curv_res = _curvature_pair(
                curv_inv_k, dist, from_residual=False
            )
            src_w, src_zr, offset, gouy = backpropagate_source_waist(
                w_k, curv_total, dist, lambda_1
            )
            shared_params = LGBeamParameters(
                waist=w_k,
                curvature_inv=curv_total,
                residual_curvature_inv=curv_res,
                curvature_radius=(
                    inf if isclose(curv_total, 0.0, abs_tol=1e-18) else 1.0 / curv_total
                ),
                center_x=cx_shared,
                center_y=cy_shared,
                source_waist=src_w,
                source_rayleigh_range=src_zr,
                waist_axial_offset=offset,
                gouy_phase_rad=gouy,
                method="shared-propagating",
                phase_reference=d_rep.phase_reference,
                objective_value=d_rep.beam_params.objective_value,
            )
            shared_decomps.append(
                decompose_lg_modes(
                    grid,
                    electric_field,
                    d_rep.omega,
                    beam_params=shared_params,
                    p_max=int(d_rep.p_values[-1]),
                    l_max=int(np.max(np.abs(d_rep.l_values))),
                    target_p=rep.target_p,
                    target_l=rep.target_l,
                    projection_method=d_rep.projection_method,
                    phase_reference=d_rep.phase_reference,
                    rcond=analyze_kwargs.get("rcond", 1e-10),
                    tikhonov_reg=analyze_kwargs.get("tikhonov_reg", 0.0),
                )
            )
        multiplane = verify_multiplane_gouy_invariance(
            shared_decomps, independent_source_waists=independent_w0s
        )
    else:
        multiplane = verify_multiplane_gouy_invariance(
            [r.decomposition for r in reports]
        )

    if save_to is not None:
        save_to.save_summary("lg_multiplane", multiplane.to_summary_dict())
    return reports, multiplane


__all__ = [
    "GouyPhasePairCheck",
    "LGBeamParameters",
    "LGHypothesisReport",
    "LGModeDecomposition",
    "LGModeRecord",
    "MultiPlaneGouyReport",
    "analyze_run_lg_modes",
    "backpropagate_source_waist",
    "compare_runs_multiplane_lg_modes",
    "compute_azimuthal_oam_spectrum",
    "compute_basis_gram_matrix",
    "decompose_lg_modes",
    "eval_lg_mode_2d",
    "eval_lg_radial_basis",
    "fit_lg_basis_parameters",
    "format_lg_analysis_report",
    "verify_lg_hypothesis",
    "verify_multiplane_gouy_invariance",
]
