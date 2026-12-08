from dataclasses import dataclass
from math import exp, factorial, inf, pi, sqrt
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import eval_genlaguerre, roots_genlaguerre

from electrodynamics.constants import AU_INTENSITY_TO_W_CM2, au_length_to_meters
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.optics.beams import BeamProfile, GaussianBeam, LaguerreGaussBeam
from electrodynamics.targets.geometries import ThinSheetGeometry


def _resolve_beam(beam: Any) -> GaussianBeam | LaguerreGaussBeam:
    if not isinstance(beam, (GaussianBeam, LaguerreGaussBeam)):
        raise TypeError(
            f"Expected GaussianBeam or LaguerreGaussBeam, got {type(beam).__name__}"
        )
    return beam


def compute_lg_ring_peaks_and_nulls(
    beam_radius: float,
    p: int = 0,
    l: int = 0,
    *,
    is_lg: bool = True,
    max_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes exact radial intensity peak radii and null radii for a Gaussian
    or Laguerre-Gauss mode with beam radius ``w(z) = beam_radius``.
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
    """Complete numerical and spatial characterization of the laser intensity perceived by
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
    laser_parameters: BeamProfile | Any,
    *,
    disk_radius: float,
    a_0: float,
    num_electrons: int = 50_000,
    z_position: float = 0.0,
    sampling_method: Literal["polar-grid", "fibonacci", "random"] = "random",
    seed: int = 42,
    grid_size: int = 256,
    num_continuum_nodes: int = 100_000,
) -> DiskIntensityAnalysis:
    """Analyzes spatial beam profile and distribution of effective laser intensities
    experienced by electrons uniformly distributed on a flat disk at ``z = z_position``.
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

    beam = _resolve_beam(laser_parameters)
    is_lg = isinstance(beam, LaguerreGaussBeam)
    p = beam.radial_index if is_lg else 0
    l = beam.azimuthal_index if is_lg else 0

    w_0 = beam.waist_radius
    wavelength = beam.wavelength
    z_R = beam.rayleigh_range
    w_z = w_0 * sqrt(1.0 + (z_position / z_R) ** 2)

    ring_peak_radii, null_radii = compute_lg_ring_peaks_and_nulls(
        w_z, p=p, l=l, is_lg=is_lg
    )
    zeros = np.zeros_like(ring_peak_radii)
    ring_peak_i0 = beam.transverse_intensity_normalized(
        ring_peak_radii, zeros, z_position
    )
    peak_intensity_norm_i0 = float(np.max(ring_peak_i0))
    if peak_intensity_norm_i0 <= 0.0:
        raise RuntimeError("Computed beam peak intensity must be positive.")

    ring_peak_radii_focus, _ = compute_lg_ring_peaks_and_nulls(
        w_0, p=p, l=l, is_lg=is_lg
    )
    focus_peak_i0 = beam.transverse_intensity_normalized(
        ring_peak_radii_focus, np.zeros_like(ring_peak_radii_focus), 0.0
    )
    focus_peak_intensity_norm_i0 = float(np.max(focus_peak_i0))

    ring_peak_intensities_rel = ring_peak_i0 / peak_intensity_norm_i0
    E_0 = beam.amplitude
    i0_au = (c / (8.0 * pi)) * (E_0**2)
    peak_intensity_au = i0_au * peak_intensity_norm_i0
    peak_intensity_w_cm2 = peak_intensity_au * AU_INTENSITY_TO_W_CM2
    peak_a_rms = abs(a_0) * sqrt(0.5 * peak_intensity_norm_i0)

    interception_fraction = beam.interception_fraction(disk_radius, z_plane=z_position)

    generator = np.random.default_rng(seed)
    positions_3d = ThinSheetGeometry(
        radius=disk_radius,
        num_particles=num_electrons,
        z_center=z_position,
        thickness=0.0,
        sampling=sampling_method,
    ).sample_positions_3d(generator)

    electron_radii = np.hypot(positions_3d[:, 0], positions_3d[:, 1])
    electron_intensity_norm_i0 = beam.transverse_intensity_normalized(
        positions_3d[:, 0], positions_3d[:, 1], positions_3d[:, 2]
    )
    electron_intensity_rel = electron_intensity_norm_i0 / peak_intensity_norm_i0
    electron_intensity_w_cm2 = (
        i0_au * electron_intensity_norm_i0 * AU_INTENSITY_TO_W_CM2
    )
    electron_a_rms = abs(a_0) * np.sqrt(0.5 * electron_intensity_norm_i0)

    quad_idx = np.arange(num_continuum_nodes, dtype=np.float64)
    quad_r = disk_radius * np.sqrt((quad_idx + 0.5) / num_continuum_nodes)
    quad_i0 = beam.transverse_intensity_normalized(
        quad_r, np.zeros_like(quad_r), z_position
    )
    continuum_quad_intensity_rel = quad_i0 / peak_intensity_norm_i0
    continuum_quad_a_rms = abs(a_0) * np.sqrt(0.5 * quad_i0)

    sorted_quad = np.sort(continuum_quad_intensity_rel)
    cdf_indices = np.linspace(0, num_continuum_nodes - 1, 512, dtype=int)
    continuum_cdf_intensity_rel = sorted_quad[cdf_indices]
    continuum_cdf_prob = (cdf_indices + 0.5) / num_continuum_nodes

    interior_nulls = null_radii[1:] if (is_lg and abs(l) > 0) else null_radii
    zone_edges = [0.0, *interior_nulls.tolist(), inf]
    total_transverse_norm = beam.transverse_power_integral()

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

        n_gl = max(48, 2 * p + abs(l) + 32)
        t_gl, w_gl = np.polynomial.legendre.leggauss(n_gl)
        r_sq_lo = r_lo**2
        r_sq_hi = r_hi**2
        r_sq_nodes = 0.5 * (r_sq_hi - r_sq_lo) * t_gl + 0.5 * (r_sq_hi + r_sq_lo)
        r_nodes = np.sqrt(r_sq_nodes)
        w_area = pi * 0.5 * (r_sq_hi - r_sq_lo) * w_gl
        u_sq_nodes = beam.transverse_intensity_normalized(
            r_nodes, np.zeros_like(r_nodes), z_position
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

    max_ring_r = float(ring_peak_radii[-1]) if len(ring_peak_radii) > 0 else w_z
    plot_half_span = max(1.2 * disk_radius, 1.35 * max_ring_r, 2.5 * w_z)
    radial_profile_r = np.linspace(0.0, plot_half_span, 1024, dtype=np.float64)
    rad_i0 = beam.transverse_intensity_normalized(
        radial_profile_r, np.zeros_like(radial_profile_r), z_position
    )
    radial_profile_intensity_rel = rad_i0 / peak_intensity_norm_i0
    radial_profile_a_rms = abs(a_0) * np.sqrt(0.5 * rad_i0)

    axis_coords = np.linspace(
        -plot_half_span, plot_half_span, grid_size, dtype=np.float64
    )
    grid_x, grid_y = np.meshgrid(axis_coords, axis_coords, indexing="ij")
    grid_i0 = beam.transverse_intensity_normalized(grid_x, grid_y, z_position)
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
                analysis.ring_peak_radii,
                analysis.ring_peak_intensities_rel,
                strict=True,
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
            "Perceived intensity distribution (I / I_max) across disk electrons (sampled | exact continuum):",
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


__all__ = [
    "DiskIntensityAnalysis",
    "RingOccupancy",
    "analyze_disk_effective_intensity",
    "compute_lg_ring_peaks_and_nulls",
    "format_disk_intensity_report",
]
