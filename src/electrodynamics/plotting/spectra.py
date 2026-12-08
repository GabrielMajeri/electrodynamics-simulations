from collections.abc import Sequence
from dataclasses import dataclass
from math import pi, sqrt
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from scipy.interpolate import RegularGridInterpolator

from electrodynamics.analysis.energy import compute_spectral_energy_flux
from electrodynamics.constants import SPEED_OF_LIGHT, au_length_to_meters
from electrodynamics.detectors import FixedPlacement
from electrodynamics.detectors.geometries import DiskDetector, RectDetector
from electrodynamics.io.run_store import RunStore
from electrodynamics.io.serialization import from_json_compatible, load_json
from electrodynamics.optics.beams import LaguerreGaussBeam
from electrodynamics.plotting.detector import infer_detector_area_weights
from electrodynamics.plotting.style import (
    PlotStyle,
    _apply_axis_chrome,
    _apply_titles,
    _resolve_style,
)

type ThetaStarMode = Literal["paraxial", "incident", "d4sigma", "relativistic"]
type RadialMode = Literal["slice", "azimuthal-average"]


def plot_scattered_radiation_spectrum(
    fig: Figure,
    central_frequency: float,
    frequencies: np.ndarray,
    spectrum: np.ndarray,
    style: PlotStyle | None = None,
) -> None:
    resolved_style = _resolve_style(style)
    axes = fig.subplots(2, 2)

    values = (
        np.asarray(np.linalg.vector_norm(spectrum, axis=-1)),
        np.asarray(np.abs(spectrum[:, 0])),
        np.asarray(np.abs(spectrum[:, 1])),
        np.asarray(np.abs(spectrum[:, 2])),
    )
    labels = ("|E(\\omega)|", "|E_x(\\omega)|", "|E_y(\\omega)|", "|E_z(\\omega)|")

    for index in range(4):
        row = index // 2
        column = index % 2

        ax = axes[row, column]

        ax.plot(frequencies, values[index])
        ax.axvline(central_frequency, linestyle="--", color="orange")
        _apply_titles(fig, ax, resolved_style, title=f"${labels[index]}$")
        _apply_axis_chrome(
            ax,
            resolved_style,
            xlabel="Frequency $\\omega$",
            ylabel="Amplitude",
            grid=True,
        )

    fig.tight_layout()


def plot_laser_pulse_envelope(
    fig: Figure,
    phi_periods: np.ndarray,
    envelope: np.ndarray,
    style: PlotStyle | None = None,
) -> None:
    "Plots the laser pulse envelope as a function of phase in periods."
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle="Laser pulse envelope")
    ax.plot(phi_periods, envelope)
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="$\\phi$ (periods)",
        ylabel="Envelope",
        grid=True,
    )
    fig.tight_layout()


@dataclass(frozen=True)
class RadialSpectrumData:
    """Loaded radial-angular and frequency-resolved photon spectrum for one run."""

    angles_rad: np.ndarray
    frequencies: np.ndarray
    d2N_domega_dOmega: np.ndarray
    dN_domega: np.ndarray
    omega_ref: float
    theta_star: float
    wavelength_label: str


@dataclass(frozen=True)
class RadialSpectrumPanel:
    """Data and display metadata for a single radial-spectrum panel."""

    primary: RadialSpectrumData
    comparison: RadialSpectrumData | None = None
    panel_label: str | None = None
    omega_limits: tuple[float, float] | None = None
    theta_limits: tuple[float, float] | None = None


def plot_radial_spectrum_panels(
    panels: Sequence[RadialSpectrumPanel],
    *,
    vmin: float = 1e-4,
    vmax: float = 1.0,
    cmap_name: str = "viridis",
    style: PlotStyle | None = None,
) -> Figure:
    """Creates a two-part radial spectrum figure pairing normalized
    ``d^2 N_gamma / (d omega d Omega)`` vs. ``(theta / theta_*, omega / omega_1)``
    with its angularly integrated spectrum ``dN_gamma / d omega``.
    """
    if not panels:
        raise ValueError("At least one panel must be provided.")
    if vmin <= 0.0 or vmax <= vmin:
        raise ValueError(f"Expected 0 < vmin < vmax, got vmin={vmin}, vmax={vmax}")

    resolved_style = _resolve_style(style)
    n_panels = len(panels)

    base_cmap = plt.get_cmap(cmap_name)
    cmap = base_cmap.with_extremes(under=base_cmap(0.0), bad=base_cmap(0.0))

    fig_width = 4.15 * n_panels + (0.75 if resolved_style.show_colorbar else 0.2)
    fig = plt.figure(figsize=(fig_width, 3.6), dpi=300)

    if resolved_style.show_colorbar:
        width_ratios = [1.0] * n_panels + [0.065]
        outer_gs = GridSpec(
            1,
            n_panels + 1,
            figure=fig,
            width_ratios=width_ratios,
            wspace=0.28,
            left=0.07 if n_panels > 1 else 0.14,
            right=0.92,
            top=0.88,
            bottom=0.16,
        )
    else:
        outer_gs = GridSpec(
            1,
            n_panels,
            figure=fig,
            wspace=0.28,
            left=0.07 if n_panels > 1 else 0.14,
            right=0.97,
            top=0.88,
            bottom=0.16,
        )

    last_mesh = None
    panel_axes_pairs: list[tuple[Any, Any, str | None]] = []

    for idx, panel in enumerate(panels):
        sub_gs = outer_gs[0, idx].subgridspec(
            1, 2, width_ratios=[2.25, 1.0], wspace=0.05
        )
        ax_map = fig.add_subplot(sub_gs[0, 0])
        ax_spec = fig.add_subplot(sub_gs[0, 1], sharey=ax_map)

        primary = panel.primary
        theta_norm = primary.angles_rad / primary.theta_star
        omega_norm = primary.frequencies / primary.omega_ref

        d2n = np.asarray(primary.d2N_domega_dOmega, dtype=np.float64)
        peak_2d = float(np.nanmax(d2n)) if d2n.size > 0 else 0.0
        d2n_norm = d2n / peak_2d if peak_2d > 0.0 else d2n
        d2n_plot = np.where(d2n_norm > 0.0, d2n_norm, vmin * 0.1)

        last_mesh = ax_map.pcolormesh(
            theta_norm,
            omega_norm,
            d2n_plot.T,
            cmap=cmap,
            norm=LogNorm(vmin=vmin, vmax=vmax),
            shading="auto",
            rasterized=True,
        )

        ax_map.text(
            0.96,
            0.04,
            r"$d^2 N_\gamma / d\omega\, d\Omega$",
            transform=ax_map.transAxes,
            ha="right",
            va="bottom",
            color="white",
            fontsize=8.5,
            bbox={
                "facecolor": "black",
                "alpha": 0.78,
                "edgecolor": "none",
                "pad": 2.0,
            },
        )

        if panel.theta_limits is not None:
            ax_map.set_xlim(*panel.theta_limits)
        else:
            ax_map.set_xlim(float(theta_norm[0]), float(theta_norm[-1]))

        if panel.omega_limits is not None:
            ax_map.set_ylim(*panel.omega_limits)
        else:
            ax_map.set_ylim(float(omega_norm[0]), float(omega_norm[-1]))

        _apply_axis_chrome(
            ax_map,
            resolved_style,
            xlabel=r"$\theta / \theta_*$",
            ylabel=r"$\omega / \omega_1$",
            grid=False,
            legend=False,
        )

        dn = np.asarray(primary.dN_domega, dtype=np.float64)
        peak_1d = float(np.nanmax(dn)) if dn.size > 0 else 0.0
        dn_norm = dn / peak_1d if peak_1d > 0.0 else dn
        ax_spec.plot(
            dn_norm,
            omega_norm,
            color="black",
            linestyle="-",
            linewidth=1.25,
            label=primary.wavelength_label,
        )

        if panel.comparison is not None:
            cmp_data = panel.comparison
            cmp_omega_norm = cmp_data.frequencies / cmp_data.omega_ref
            cmp_dn = np.asarray(cmp_data.dN_domega, dtype=np.float64)
            cmp_peak = float(np.nanmax(cmp_dn)) if cmp_dn.size > 0 else 0.0
            cmp_dn_norm = cmp_dn / cmp_peak if cmp_peak > 0.0 else cmp_dn
            ax_spec.plot(
                cmp_dn_norm,
                cmp_omega_norm,
                color="tab:orange",
                linestyle="--",
                linewidth=1.15,
                label=cmp_data.wavelength_label,
            )

        ax_spec.set_xlim(0.0, 1.08)
        if resolved_style.show_ticks:
            ax_spec.set_xticks([0.0, 1.0])
            ax_spec.set_xticklabels(["0", "1"])
        ax_spec.tick_params(axis="y", labelleft=False)

        show_panel_legend = idx == 0 and panel.comparison is not None
        _apply_axis_chrome(
            ax_spec,
            resolved_style,
            xlabel=r"$dN_\gamma / d\omega$ [norm.]",
            grid=False,
            legend=show_panel_legend,
            legend_kwargs={
                "loc": "upper right",
                "frameon": False,
                "fontsize": 8.0,
                "handlelength": 1.4,
                "handletextpad": 0.4,
                "borderaxespad": 0.3,
            },
        )
        if not resolved_style.show_ticks:
            ax_spec.set_xticks([])
            ax_spec.set_yticks([])

        panel_axes_pairs.append((ax_map, ax_spec, panel.panel_label))

    if resolved_style.show_colorbar and last_mesh is not None:
        cax = fig.add_subplot(outer_gs[0, -1])
        fig.colorbar(last_mesh, cax=cax)
        if not resolved_style.show_ticks:
            cax.set_yticks([])

    if resolved_style.show_titles:
        fig.canvas.draw()
        for ax_map, ax_spec, label in panel_axes_pairs:
            if label:
                pos_left = ax_map.get_position()
                pos_right = ax_spec.get_position()
                x_mid = 0.5 * (pos_left.x0 + pos_right.x1)
                y_top = max(pos_left.y1, pos_right.y1) + 0.025
                fig.text(
                    x_mid,
                    y_top,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=11.5,
                )

    return fig


def _format_wavelength_label(wavelength_au: float) -> str:
    wavelength_m = au_length_to_meters(wavelength_au)
    wavelength_um = wavelength_m * 1e6
    if wavelength_um >= 1.0:
        if abs(wavelength_um - round(wavelength_um)) < 0.02:
            return f"${round(wavelength_um)}\\,\\mu\\mathrm{{m}}$"
        return f"${wavelength_um:.2f}\\,\\mu\\mathrm{{m}}$"
    wavelength_nm = wavelength_m * 1e9
    if abs(wavelength_nm - 800.0) < 1.0:
        return "$800\\,\\mathrm{nm}$"
    if abs(wavelength_nm - round(wavelength_nm)) < 0.5:
        return f"${round(wavelength_nm)}\\,\\mathrm{{nm}}$"
    return f"${wavelength_nm:.1f}\\,\\mathrm{{nm}}$"


def _compute_flux_to_photon_solid_angle(
    electric_field: np.ndarray,
    magnetic_field: np.ndarray | None,
    coords_3d: np.ndarray,
    frequencies: np.ndarray,
    theta_re_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    x = coords_3d[..., 0]
    y = coords_3d[..., 1]
    z = coords_3d[..., 2]
    r_sq = x**2 + y**2 + z**2
    r_norm = np.sqrt(r_sq)
    cos_theta = np.where(r_norm > 0.0, np.abs(z) / r_norm, 1.0)

    use_poynting = magnetic_field is not None and np.isclose(theta_re_rad, 0.0)
    if use_poynting and magnetic_field is not None:
        z_sign = -1.0 if np.mean(z) <= 0.0 else 1.0
        d2U_domega_dA = compute_spectral_energy_flux(
            electric_field,
            magnetic_field,
            normal_vector=(0.0, 0.0, z_sign),
        )
        d2U_domega_dA = np.maximum(d2U_domega_dA, 0.0)
    else:
        e_sq = np.sum(np.abs(electric_field) ** 2, axis=-1)
        d2U_domega_dA = SPEED_OF_LIGHT * e_sq * cos_theta[..., None]

    freqs = np.asarray(frequencies, dtype=np.float64)
    geom_factor = (r_sq / np.maximum(cos_theta, 1e-12))[..., None]
    d2N_domega_dOmega = (geom_factor / freqs) * d2U_domega_dA
    return d2U_domega_dA, d2N_domega_dOmega


def _extract_radial_line_from_grid(
    d2N_grid: np.ndarray,
    local_coords_2d: np.ndarray,
    detector_params: object,
    radial_mode: RadialMode,
    azimuth_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    z_dist = float(np.mean(np.abs(local_coords_2d[..., 2])))
    x = local_coords_2d[..., 0]
    y = local_coords_2d[..., 1]

    if isinstance(detector_params, DiskDetector) or getattr(
        detector_params, "is_polar", False
    ):
        radii_1d = np.hypot(x[:, 0], y[:, 0])
        angles_rad = np.arctan2(radii_1d, z_dist)
        if radial_mode == "azimuthal-average":
            return angles_rad, np.mean(d2N_grid, axis=1)
        phi_1d = np.mod(np.arctan2(y[0, :], x[0, :]), 2.0 * np.pi)
        target_phi = np.deg2rad(azimuth_deg) % (2.0 * np.pi)
        diffs = np.abs(np.angle(np.exp(1j * (phi_1d - target_phi))))
        phi_idx = int(np.argmin(diffs))
        return angles_rad, d2N_grid[:, phi_idx, :]

    xs = x[:, 0]
    ys = y[0, :]
    rho_max = min(float(np.max(np.abs(xs))), float(np.max(np.abs(ys))))
    num_radial = max(len(xs) // 2, 32)
    radii_1d = np.linspace(0.0, rho_max, num_radial)
    angles_rad = np.arctan2(radii_1d, z_dist)

    interp = RegularGridInterpolator(
        (xs, ys),
        d2N_grid,
        bounds_error=False,
        fill_value=0.0,
    )

    if radial_mode == "azimuthal-average":
        phis = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        rr, pp = np.meshgrid(radii_1d, phis, indexing="ij")
        pts = np.stack((rr * np.cos(pp), rr * np.sin(pp)), axis=-1)
        vals = interp(pts)
        return angles_rad, np.mean(vals, axis=1)

    target_phi = np.deg2rad(azimuth_deg)
    pts = np.stack(
        (radii_1d * np.cos(target_phi), radii_1d * np.sin(target_phi)), axis=-1
    )
    return angles_rad, interp(pts)


def _load_from_radial_npz(
    npz_path: Path,
    omega_ref: float,
    theta_star: float,
    wavelength_label: str,
    *,
    fallback_dist: float = 0.0,
    theta_re_rad: float = 0.0,
) -> RadialSpectrumData:
    with np.load(npz_path) as data:
        keys = set(data.files)
        if "frequencies" not in keys:
            raise ValueError(
                f"'{npz_path}' must contain a 'frequencies' array; found keys {sorted(keys)}"
            )
        frequencies = np.asarray(data["frequencies"], dtype=np.float64)

        if "theta_star" in keys:
            theta_star = float(data["theta_star"])
        if "omega_1" in keys:
            omega_ref = float(data["omega_1"])

        if "angles_rad" in keys:
            angles_rad = np.asarray(data["angles_rad"], dtype=np.float64)
        elif "theta_rad" in keys:
            angles_rad = np.asarray(data["theta_rad"], dtype=np.float64)
        elif "theta_over_theta_star" in keys:
            angles_rad = (
                np.asarray(data["theta_over_theta_star"], dtype=np.float64) * theta_star
            )
        elif "radii" in keys and "detector_distance" in keys:
            radii = np.asarray(data["radii"], dtype=np.float64)
            dist = float(data["detector_distance"])
            angles_rad = np.arctan2(radii, dist)
        else:
            raise ValueError(
                f"'{npz_path}' must provide 'angles_rad', 'theta_rad', 'theta_over_theta_star', "
                "or ('radii', 'detector_distance')."
            )

        if "d2N_domega_dOmega" in keys:
            d2N = np.asarray(data["d2N_domega_dOmega"], dtype=np.float64)
        elif "d2U_domega_dOmega" in keys:
            d2U = np.asarray(data["d2U_domega_dOmega"], dtype=np.float64)
            d2N = d2U / frequencies[None, :]
        elif "electric_field" in keys:
            E_rad = np.asarray(data["electric_field"])
            B_rad = (
                np.asarray(data["magnetic_field"]) if "magnetic_field" in keys else None
            )
            dist = (
                float(data["detector_distance"])
                if "detector_distance" in keys
                else fallback_dist
            )
            rho = dist * np.tan(angles_rad)
            coords = np.stack(
                (rho, np.zeros_like(rho), np.full_like(rho, -abs(dist))), axis=-1
            )
            _, d2N = _compute_flux_to_photon_solid_angle(
                E_rad,
                B_rad,
                coords,
                frequencies,
                theta_re_rad=theta_re_rad,
            )
        else:
            raise ValueError(
                f"'{npz_path}' must provide 'd2N_domega_dOmega', 'd2U_domega_dOmega', or 'electric_field'."
            )

        if "dN_domega" in keys:
            dN = np.asarray(data["dN_domega"], dtype=np.float64)
        elif "dU_domega" in keys:
            dN = np.asarray(data["dU_domega"], dtype=np.float64) / frequencies
        else:
            dN = np.asarray(
                2.0
                * pi
                * np.trapezoid(d2N * np.sin(angles_rad)[:, None], angles_rad, axis=0)
            )

    order_a = np.argsort(angles_rad)
    order_f = np.argsort(frequencies)
    return RadialSpectrumData(
        angles_rad=angles_rad[order_a],
        frequencies=frequencies[order_f],
        d2N_domega_dOmega=d2N[np.ix_(order_a, order_f)],
        dN_domega=dN[order_f],
        omega_ref=omega_ref,
        theta_star=theta_star,
        wavelength_label=wavelength_label,
    )


def _theta_star_from_beam(
    omega_ref: float,
    waist_radius: float,
    wavelength_0: float,
    theta_star_mode: ThetaStarMode,
    *,
    gamma: float = 1.0,
    radial_index: int = 0,
    azimuthal_index: int = 0,
) -> float:
    if theta_star_mode == "relativistic":
        if gamma <= 0.0:
            raise ValueError("theta_star_mode='relativistic' requires gamma > 0")
        return 1.0 / gamma
    wavelength_1 = (2.0 * pi * SPEED_OF_LIGHT) / omega_ref
    if theta_star_mode == "incident":
        return wavelength_0 / (pi * waist_radius)
    theta_0 = wavelength_1 / (pi * waist_radius)
    if theta_star_mode == "paraxial":
        return theta_0
    if theta_star_mode == "d4sigma":
        return theta_0 * sqrt(2.0 * radial_index + abs(azimuthal_index) + 1.0)
    raise ValueError(f"Unknown theta_star_mode '{theta_star_mode}'")


def _infer_detector_geometry_from_grid(
    local_coords_2d: np.ndarray, config: Any | None = None
) -> DiskDetector | RectDetector:
    if config is not None:
        from electrodynamics.engine.observables import Detector2D, DetectorMultifreq

        for obs in config.observables:
            if isinstance(obs, (Detector2D, DetectorMultifreq)):
                placement = obs.placement
                if isinstance(placement, FixedPlacement):
                    geom = placement.geometry
                    if isinstance(geom, (DiskDetector, RectDetector)):
                        return geom

    x = local_coords_2d[..., 0]
    y = local_coords_2d[..., 1]
    r = np.hypot(x, y)
    if not np.allclose(x[:, :1], x) and np.allclose(r[:, :1], r):
        return DiskDetector(
            radius=float(np.max(r)),
            num_radial=local_coords_2d.shape[0],
            num_azimuthal=local_coords_2d.shape[1],
        )
    return RectDetector(
        width=float(np.max(x) - np.min(x)),
        height=float(np.max(y) - np.min(y)),
        grid_size_x=local_coords_2d.shape[0],
        grid_size_y=local_coords_2d.shape[1],
    )


def load_radial_spectrum_from_run(
    run_dir: Path,
    *,
    reference_frequency: float | None = None,
    theta_star: float | None = None,
    theta_star_mode: ThetaStarMode = "paraxial",
    radial_mode: RadialMode = "slice",
    azimuth_deg: float = 0.0,
    label_override: str | None = None,
) -> RadialSpectrumData:
    """Loads radially and spectrally resolved photon spectrum data from a ``RunStore``
    or legacy run directory.
    """
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: '{run_dir}'")

    if (run_dir / "config.json").is_file():
        store = RunStore.open(run_dir)
        raw = store.load_config()
        cfg = from_json_compatible(raw["config"])
        kin = raw["kinematics"]
        beam = cfg.fields.primary_pulse().beam
        omega_ref = float(
            reference_frequency
            if reference_frequency is not None
            else kin.get("reflected_frequency_au", beam.frequency)
        )
        p_idx = beam.radial_index if isinstance(beam, LaguerreGaussBeam) else 0
        l_idx = beam.azimuthal_index if isinstance(beam, LaguerreGaussBeam) else 0
        waist = float(getattr(beam, "waist_radius", beam.wavelength))
        resolved_theta_star = (
            float(theta_star)
            if theta_star is not None
            else _theta_star_from_beam(
                omega_ref,
                waist,
                beam.wavelength,
                theta_star_mode,
                gamma=float(kin.get("gamma", 1.0)),
                radial_index=p_idx,
                azimuthal_index=l_idx,
            )
        )
        wavelength_label = (
            label_override
            if label_override is not None
            else _format_wavelength_label(beam.wavelength)
        )
        theta_re = float(kin.get("theta_re_rad", 0.0))

        if store.has_observable("radial_spectrum"):
            return _load_from_radial_npz(
                store.observable_path("radial_spectrum"),
                omega_ref,
                resolved_theta_star,
                wavelength_label,
                theta_re_rad=theta_re,
            )

        if store.has_observable("detector_multifreq"):
            mf = store.load_observable("detector_multifreq")
            local_coords_2d = np.asarray(mf["local_coords_2d"], dtype=np.float64)
            det_geom = _infer_detector_geometry_from_grid(local_coords_2d, cfg)
            E_mf = np.asarray(mf["electric_field"])
            if E_mf.ndim == 3:
                E_mf = det_geom.reshape_to_grid(E_mf)
            B_mf = np.asarray(mf["magnetic_field"]) if "magnetic_field" in mf else None
            if B_mf is not None and B_mf.ndim == 3:
                B_mf = det_geom.reshape_to_grid(B_mf)
            frequencies = np.asarray(mf["frequencies"], dtype=np.float64)
            area_weights = (
                np.asarray(mf["area_weights_2d"], dtype=np.float64)
                if "area_weights_2d" in mf
                else infer_detector_area_weights(local_coords_2d, det_geom)
            )
            assert area_weights is not None
            d2U_domega_dA, d2N_grid = _compute_flux_to_photon_solid_angle(
                E_mf, B_mf, local_coords_2d, frequencies, theta_re_rad=theta_re
            )
            dN_domega = (
                np.sum(d2U_domega_dA * area_weights[:, :, None], axis=(0, 1))
                / frequencies
            )
            angles_rad, d2N_radial = _extract_radial_line_from_grid(
                d2N_grid,
                local_coords_2d,
                det_geom,
                radial_mode=radial_mode,
                azimuth_deg=azimuth_deg,
            )
            order_a = np.argsort(angles_rad)
            order_f = np.argsort(frequencies)
            return RadialSpectrumData(
                angles_rad=angles_rad[order_a],
                frequencies=frequencies[order_f],
                d2N_domega_dOmega=d2N_radial[np.ix_(order_a, order_f)],
                dN_domega=dN_domega[order_f],
                omega_ref=omega_ref,
                theta_star=resolved_theta_star,
                wavelength_label=wavelength_label,
            )

        raise FileNotFoundError(
            f"RunStore '{run_dir}' does not contain 'radial_spectrum' or 'detector_multifreq'."
        )

    # Legacy run fallback (configuration.json + radial_spectrum.npz / detector_*.npy)
    cfg_path = run_dir / "configuration.json"
    cfg_dict = load_json(cfg_path) if cfg_path.is_file() else {}
    laser_cfg = cfg_dict.get("laser_parameters", {})
    if reference_frequency is not None:
        omega_ref = float(reference_frequency)
    else:
        omega_ref = float(
            next(
                (
                    cfg_dict[k]
                    for k in (
                        "radial_spectrum_omega_1_au",
                        "reflected_frequency_au",
                        "central_frequency_au",
                    )
                    if k in cfg_dict and cfg_dict[k] is not None
                ),
                laser_cfg.get("frequency", 0.0),
            )
        )
        if omega_ref <= 0.0:
            raise ValueError(
                "Could not determine reference frequency omega_1 from configuration.json."
            )

    if theta_star is not None:
        resolved_theta_star = float(theta_star)
    elif (
        theta_star_mode == "paraxial"
        and cfg_dict.get("radial_spectrum_theta_star_rad") is not None
    ):
        resolved_theta_star = float(cfg_dict["radial_spectrum_theta_star_rad"])
    else:
        resolved_theta_star = _theta_star_from_beam(
            omega_ref,
            float(laser_cfg.get("waist_radius", 1.0)),
            float(laser_cfg.get("wavelength", 1.0)),
            theta_star_mode,
            gamma=float(
                cfg_dict.get("gamma", cfg_dict.get("electrons_initial_gamma", 1.0))
            ),
            radial_index=int(laser_cfg.get("radial_index", 0)),
            azimuthal_index=int(laser_cfg.get("azimuthal_index", 0)),
        )

    wavelength_label = (
        label_override
        if label_override is not None
        else (
            _format_wavelength_label(float(laser_cfg["wavelength"]))
            if "wavelength" in laser_cfg
            else run_dir.name
        )
    )
    fallback_dist = float(
        cfg_dict.get(
            "actual_detector_distance_lambda",
            cfg_dict.get("detector_distance_lambda", 5000.0),
        )
    ) * float(laser_cfg.get("wavelength", 1.0))

    npz_path = run_dir / "radial_spectrum.npz"
    if npz_path.is_file():
        return _load_from_radial_npz(
            npz_path,
            omega_ref,
            resolved_theta_star,
            wavelength_label,
            fallback_dist=fallback_dist,
            theta_re_rad=float(cfg_dict.get("theta_re_rad", 0.0)),
        )

    mf_e_path = run_dir / "detector_electric_field_multifreq.npy"
    coords_path = run_dir / "detector_local_coords.npy"
    if mf_e_path.is_file() and coords_path.is_file():
        local_coords_2d = np.asarray(np.load(coords_path), dtype=np.float64)
        det_geom = _infer_detector_geometry_from_grid(local_coords_2d)
        E_mf = np.asarray(np.load(mf_e_path))
        if E_mf.ndim == 3:
            E_mf = det_geom.reshape_to_grid(E_mf)
        mf_b_path = run_dir / "detector_magnetic_field_multifreq.npy"
        B_mf = np.asarray(np.load(mf_b_path)) if mf_b_path.is_file() else None
        if B_mf is not None and B_mf.ndim == 3:
            B_mf = det_geom.reshape_to_grid(B_mf)
        num_freq = E_mf.shape[2]
        freq_arr: np.ndarray | None = None
        for name in (
            "detector_multifreq_frequencies.npy",
            "detector_energy_spectrum_frequencies.npy",
            "spectrum_frequencies.npy",
        ):
            cand = run_dir / name
            if cand.is_file():
                arr = np.asarray(np.load(cand), dtype=np.float64)
                if arr.ndim == 1 and arr.shape[0] == num_freq:
                    freq_arr = arr
                    break
        if freq_arr is None:
            raise FileNotFoundError(
                f"No frequency array of length {num_freq} found in '{run_dir}'."
            )
        weights_path = run_dir / "detector_area_weights.npy"
        area_weights = (
            np.asarray(np.load(weights_path), dtype=np.float64)
            if weights_path.is_file()
            else infer_detector_area_weights(local_coords_2d, det_geom)
        )
        assert area_weights is not None
        d2U_domega_dA, d2N_grid = _compute_flux_to_photon_solid_angle(
            E_mf,
            B_mf,
            local_coords_2d,
            freq_arr,
            theta_re_rad=float(cfg_dict.get("theta_re_rad", 0.0)),
        )
        dN_domega = (
            np.sum(d2U_domega_dA * area_weights[:, :, None], axis=(0, 1)) / freq_arr
        )
        angles_rad, d2N_radial = _extract_radial_line_from_grid(
            d2N_grid,
            local_coords_2d,
            det_geom,
            radial_mode=radial_mode,
            azimuth_deg=azimuth_deg,
        )
        order_a = np.argsort(angles_rad)
        order_f = np.argsort(freq_arr)
        return RadialSpectrumData(
            angles_rad=angles_rad[order_a],
            frequencies=freq_arr[order_f],
            d2N_domega_dOmega=d2N_radial[np.ix_(order_a, order_f)],
            dN_domega=dN_domega[order_f],
            omega_ref=omega_ref,
            theta_star=resolved_theta_star,
            wavelength_label=wavelength_label,
        )

    raise FileNotFoundError(
        f"Run directory '{run_dir}' does not contain 2D (angle, frequency) spectrum data."
    )
