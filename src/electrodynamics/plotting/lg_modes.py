from math import pi
from typing import Any

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from electrodynamics.analysis.lg_modes import (
    LGModeDecomposition,
    MultiPlaneGouyReport,
)
from electrodynamics.detectors.geometries import DetectorGeometry
from electrodynamics.plotting.detector import (
    _infer_is_polar_grid,
    plot_detector_scalar_panel,
)
from electrodynamics.plotting.style import (
    PlotStyle,
    _apply_axis_chrome,
    _apply_titles,
    _maybe_colorbar,
    _resolve_style,
)


def _compute_radial_amplitude_profile(
    local_coords_2d: np.ndarray,
    field_perp: np.ndarray,
    is_polar: bool,
) -> tuple[np.ndarray, np.ndarray]:
    amp_sq = np.sum(np.square(np.abs(field_perp)), axis=-1)
    if is_polar:
        r_1d = np.hypot(local_coords_2d[:, 0, 0], local_coords_2d[:, 0, 1])
        amp_1d = np.sqrt(np.mean(amp_sq, axis=1))
        order = np.argsort(r_1d)
        return r_1d[order], amp_1d[order]

    r_flat = np.hypot(local_coords_2d[..., 0], local_coords_2d[..., 1]).ravel()
    amp_sq_flat = amp_sq.ravel()
    r_max = float(
        min(
            np.max(np.abs(local_coords_2d[..., 0])),
            np.max(np.abs(local_coords_2d[..., 1])),
        )
    )
    n_bins = max(12, min(32, min(local_coords_2d.shape[:2]) // 2))
    edges = np.linspace(0.0, r_max, n_bins + 1)
    centers: list[float] = []
    amps: list[float] = []
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (r_flat >= edges[i]) & (r_flat <= edges[i + 1])
        else:
            mask = (r_flat >= edges[i]) & (r_flat < edges[i + 1])
        if np.any(mask):
            centers.append(float(0.5 * (edges[i] + edges[i + 1])))
            amps.append(float(np.sqrt(np.mean(amp_sq_flat[mask]))))
    return np.asarray(centers, dtype=np.float64), np.asarray(amps, dtype=np.float64)


def _compensated_component_phase(
    detector_positions: np.ndarray,
    field_2d: np.ndarray,
    wave_number: float,
    comp_idx: int,
    is_polar: bool,
) -> np.ndarray:
    e_comp = field_2d[..., comp_idx]
    r_det = np.linalg.norm(detector_positions, axis=-1)
    if is_polar:
        r_center = abs(float(detector_positions[0, 0, 2]))
    else:
        r_center = abs(
            float(
                detector_positions[
                    detector_positions.shape[0] // 2,
                    detector_positions.shape[1] // 2,
                    2,
                ]
            )
        )
    return np.angle(e_comp * np.exp(-1j * wave_number * (r_det - r_center)))


def plot_lg_modal_spectrum(
    fig: Figure,
    decomposition: LGModeDecomposition,
    *,
    target_mode: tuple[int, int] | None = None,
    title: str | None = None,
    style: PlotStyle | None = None,
) -> None:
    """Plots 2D LG modal power spectrum ``P_{p,l}`` and azimuthal OAM distribution ``P_l``."""
    resolved_style = _resolve_style(style)
    fig.set_size_inches(12.2, 4.8)
    axes = fig.subplots(1, 2)

    p_vals = decomposition.p_values
    l_vals = decomposition.l_values
    power_pct = 100.0 * decomposition.power_fraction_total
    floor_pct = 1e-3
    power_plot = np.maximum(power_pct, floor_pct)

    im = axes[0].imshow(
        power_plot,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        norm=LogNorm(vmin=floor_pct, vmax=100.0),
    )
    axes[0].set_xticks(np.arange(len(l_vals)))
    axes[0].set_xticklabels([str(int(v)) for v in l_vals])
    axes[0].set_yticks(np.arange(len(p_vals)))
    axes[0].set_yticklabels([str(int(v)) for v in p_vals])

    for i in range(len(p_vals)):
        for j in range(len(l_vals)):
            val = float(power_pct[i, j])
            if val >= 0.5:
                color = "black" if val >= 20.0 else "white"
                axes[0].text(
                    j,
                    i,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=7.5,
                    fontweight="bold",
                )

    highlight = target_mode if target_mode is not None else decomposition.dominant_mode
    p_list = p_vals.tolist()
    l_list = l_vals.tolist()
    if highlight[0] in p_list and highlight[1] in l_list:
        hi_r = p_list.index(highlight[0])
        hi_c = l_list.index(highlight[1])
        axes[0].add_patch(
            Rectangle(
                (hi_c - 0.5, hi_r - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor="cyan",
                linewidth=2.0,
            )
        )

    _maybe_colorbar(fig, im, resolved_style, ax=axes[0], label="Modal Power (%)")
    _apply_titles(
        fig,
        axes[0],
        resolved_style,
        title=r"Modal Power Spectrum $P_{p,\ell}$ (%)",
    )
    _apply_axis_chrome(
        axes[0],
        resolved_style,
        xlabel=r"Azimuthal index $\ell$",
        ylabel=r"Radial index $p$",
    )

    # Right panel: basis-independent vs modal azimuthal OAM spectrum
    width = 0.38
    axes[1].bar(
        l_vals - 0.5 * width,
        100.0 * decomposition.azimuthal_power_basis_independent,
        width=width,
        label="Basis-independent FFT",
        color="tab:blue",
        alpha=0.85,
    )
    axes[1].bar(
        l_vals + 0.5 * width,
        100.0 * decomposition.azimuthal_power_modal,
        width=width,
        label=r"LG modal sum $\sum_p P_{p,\ell}$",
        color="tab:orange",
        alpha=0.85,
    )
    axes[1].set_xticks(l_vals)
    axes[1].set_ylim(0.0, 108.0)

    bp = decomposition.beam_params
    summary_text = (
        f"$\\langle\\ell\\rangle_{{\\mathrm{{LG}}}} = {decomposition.oam_per_photon_lg:.3f}$\n"
        f"$M^2_{{\\mathrm{{modal}}}} = {decomposition.m2_modal:.2f}$\n"
        f"$\\varepsilon_{{\\mathrm{{rec}}}} = {decomposition.complex_l2_residual:.2e}$\n"
        f"$w_{{0,\\mathrm{{rec}}}} = {bp.source_waist / decomposition.wavelength:.1f}\\,\\lambda_1$"
    )
    axes[1].text(
        0.03,
        0.95,
        summary_text,
        transform=axes[1].transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85},
    )

    _apply_titles(
        fig,
        axes[1],
        resolved_style,
        title=r"Azimuthal OAM Spectrum $P_\ell$",
    )
    _apply_axis_chrome(
        axes[1],
        resolved_style,
        xlabel=r"Azimuthal index $\ell$",
        ylabel="Power fraction (%)",
        grid=True,
        grid_kwargs={"alpha": 0.3, "linestyle": "--"},
        legend=True,
        legend_kwargs={"loc": "upper right", "fontsize": 8.5},
    )

    default_suptitle = (
        f"Circular LG Decomposition ({decomposition.projection_method}, "
        f"captured {decomposition.captured_power_fraction * 100:.1f}%)"
    )
    _apply_titles(
        fig,
        None,
        resolved_style,
        suptitle=default_suptitle if title is None else title,
        suptitle_kwargs={"fontsize": 12},
    )
    fig.tight_layout()


def plot_lg_field_reconstruction(
    fig: Figure,
    local_coords_2d: np.ndarray,
    electric_field: np.ndarray,
    decomposition: LGModeDecomposition,
    *,
    laser_wavelength: float,
    detector_parameters: DetectorGeometry | None = None,
    title: str | None = None,
    style: PlotStyle | None = None,
) -> None:
    """Plots a 2x3 complex field reconstruction comparison:
    top row ``(|E|, |E_rec|, |E - E_rec| / max|E|)``,
    bottom row ``(phase E, phase E_rec, 1D radial amplitude cut)``.
    """
    resolved_style = _resolve_style(style)
    fig.set_size_inches(15.0, 8.8)
    axes = fig.subplots(2, 3)

    is_polar = _infer_is_polar_grid(local_coords_2d, detector_parameters)
    e_perp_sim = np.asarray(electric_field, dtype=np.complex128)[..., :2]
    e_perp_rec = np.asarray(decomposition.reconstructed_field_2d, dtype=np.complex128)[
        ..., :2
    ]

    amp_sim = np.sqrt(np.sum(np.square(np.abs(e_perp_sim)), axis=-1))
    amp_rec = np.sqrt(np.sum(np.square(np.abs(e_perp_rec)), axis=-1))
    amp_max = max(float(np.max(amp_sim)), 1e-30)
    err_norm = (
        np.sqrt(np.sum(np.square(np.abs(e_perp_sim - e_perp_rec)), axis=-1)) / amp_max
    )

    comp_idx = (
        0
        if np.max(np.abs(e_perp_sim[..., 0]))
        >= np.max(np.abs(e_perp_sim[..., 1])) * 0.5
        else 1
    )
    k_1 = (2.0 * pi) / decomposition.wavelength
    phase_sim = _compensated_component_phase(
        local_coords_2d, e_perp_sim, k_1, comp_idx, is_polar
    )
    phase_rec = _compensated_component_phase(
        local_coords_2d, e_perp_rec, k_1, comp_idx, is_polar
    )

    im00 = plot_detector_scalar_panel(
        axes[0, 0],
        local_coords_2d,
        amp_sim,
        laser_wavelength,
        cmap="inferno",
        vmin=0.0,
        vmax=amp_max,
        detector_parameters=detector_parameters,
    )
    im01 = plot_detector_scalar_panel(
        axes[0, 1],
        local_coords_2d,
        amp_rec,
        laser_wavelength,
        cmap="inferno",
        vmin=0.0,
        vmax=amp_max,
        detector_parameters=detector_parameters,
    )
    im02 = plot_detector_scalar_panel(
        axes[0, 2],
        local_coords_2d,
        err_norm,
        laser_wavelength,
        cmap="magma",
        vmin=0.0,
        vmax=max(float(np.max(err_norm)), 1e-6),
        detector_parameters=detector_parameters,
    )
    im10 = plot_detector_scalar_panel(
        axes[1, 0],
        local_coords_2d,
        phase_sim,
        laser_wavelength,
        cmap="twilight",
        vmin=-pi,
        vmax=pi,
        detector_parameters=detector_parameters,
    )
    im11 = plot_detector_scalar_panel(
        axes[1, 1],
        local_coords_2d,
        phase_rec,
        laser_wavelength,
        cmap="twilight",
        vmin=-pi,
        vmax=pi,
        detector_parameters=detector_parameters,
    )

    _maybe_colorbar(
        fig, im00, resolved_style, ax=axes[0, 0], label=r"$|E_\perp|$ (a.u.)"
    )
    _maybe_colorbar(
        fig,
        im01,
        resolved_style,
        ax=axes[0, 1],
        label=r"$|E_{\perp,\mathrm{rec}}|$ (a.u.)",
    )
    _maybe_colorbar(
        fig,
        im02,
        resolved_style,
        ax=axes[0, 2],
        label=r"$|\Delta E_\perp| / \max|E_\perp|$",
    )
    _maybe_colorbar(fig, im10, resolved_style, ax=axes[1, 0], label="Phase (rad)")
    _maybe_colorbar(fig, im11, resolved_style, ax=axes[1, 1], label="Phase (rad)")

    r_sim, prof_sim = _compute_radial_amplitude_profile(
        local_coords_2d, e_perp_sim, is_polar
    )
    r_rec, prof_rec = _compute_radial_amplitude_profile(
        local_coords_2d, e_perp_rec, is_polar
    )
    axes[1, 2].plot(
        r_sim / laser_wavelength,
        prof_sim / amp_max,
        "o-",
        markersize=3.0,
        linewidth=1.5,
        label="Simulated",
    )
    axes[1, 2].plot(
        r_rec / laser_wavelength,
        prof_rec / amp_max,
        "--",
        linewidth=1.8,
        label="LG reconstructed",
    )

    panel_specs: list[tuple[Any, str, str, str]] = [
        (axes[0, 0], r"Simulated $|E_\perp|$", r"$x / \lambda_0$", r"$y / \lambda_0$"),
        (
            axes[0, 1],
            r"Reconstructed $|E_{\perp,\mathrm{rec}}|$",
            r"$x / \lambda_0$",
            r"$y / \lambda_0$",
        ),
        (
            axes[0, 2],
            rf"Normalized Residual ($\varepsilon_{{L^2}} = {decomposition.complex_l2_residual:.2e}$)",
            r"$x / \lambda_0$",
            r"$y / \lambda_0$",
        ),
        (axes[1, 0], "Simulated Vortex Phase", r"$x / \lambda_0$", r"$y / \lambda_0$"),
        (
            axes[1, 1],
            "Reconstructed Vortex Phase",
            r"$x / \lambda_0$",
            r"$y / \lambda_0$",
        ),
    ]
    for ax, ax_title, xl, yl in panel_specs:
        _apply_titles(fig, ax, resolved_style, title=ax_title)
        _apply_axis_chrome(ax, resolved_style, xlabel=xl, ylabel=yl)

    _apply_titles(fig, axes[1, 2], resolved_style, title="Azimuthal-RMS Radial Profile")
    _apply_axis_chrome(
        axes[1, 2],
        resolved_style,
        xlabel=r"$r / \lambda_0$",
        ylabel=r"$\sqrt{\langle |E_\perp|^2 \rangle_\phi} / \max|E_\perp|$",
        grid=True,
        grid_kwargs={"alpha": 0.3, "linestyle": "--"},
        legend=True,
        legend_kwargs={"loc": "upper right", "fontsize": 9},
    )

    default_suptitle = (
        f"LG Field Reconstruction (dominant ({decomposition.dominant_mode[0]}, {decomposition.dominant_mode[1]}), "
        f"P={decomposition.dominant_mode_power * 100:.1f}%)"
    )
    _apply_titles(
        fig,
        None,
        resolved_style,
        suptitle=default_suptitle if title is None else title,
        suptitle_kwargs={"fontsize": 12.5},
    )
    fig.tight_layout()


def plot_lg_multiplane_invariance(
    fig: Figure,
    multiplane_report: MultiPlaneGouyReport,
    *,
    title: str | None = None,
    style: PlotStyle | None = None,
) -> None:
    """Plots multi-plane modal power invariance and Gouy-phase / beam-waist propagation."""
    resolved_style = _resolve_style(style)
    fig.set_size_inches(12.2, 4.6)
    axes = fig.subplots(1, 2)

    zr_mean = max(float(np.mean(multiplane_report.rayleigh_ranges)), 1e-30)
    z_norm = multiplane_report.distances / zr_mean

    for col, (p_idx, l_idx) in enumerate(multiplane_report.tracked_modes):
        axes[0].plot(
            z_norm,
            100.0 * multiplane_report.top_mode_powers_by_plane[:, col],
            "o-",
            linewidth=1.7,
            label=rf"$\mathrm{{LG}}_{{{p_idx},{l_idx}}}$",
        )
    axes[0].set_ylim(0.0, 105.0)
    _apply_titles(
        fig, axes[0], resolved_style, title=r"Modal Power Invariance $P_{p,\ell}(z)$"
    )
    _apply_axis_chrome(
        axes[0],
        resolved_style,
        xlabel=r"Propagation distance $z / z_{R,1}$",
        ylabel="Modal power fraction (%)",
        grid=True,
        grid_kwargs={"alpha": 0.3, "linestyle": "--"},
        legend=True,
        legend_kwargs={"loc": "best", "fontsize": 8.5},
    )

    if multiplane_report.gouy_test_applicable and multiplane_report.gouy_pair_checks:
        pred = np.array(
            [c.predicted_phase_diff_rad for c in multiplane_report.gouy_pair_checks],
            dtype=np.float64,
        )
        meas = np.array(
            [c.measured_phase_diff_rad for c in multiplane_report.gouy_pair_checks],
            dtype=np.float64,
        )
        axes[1].plot(
            [-pi, pi], [-pi, pi], "k--", linewidth=1.2, label="Ideal Gouy shift"
        )
        axes[1].scatter(
            pred, meas, s=45, color="tab:red", zorder=3, label="Measured pairs"
        )
        axes[1].set_xlim(-pi * 1.05, pi * 1.05)
        axes[1].set_ylim(-pi * 1.05, pi * 1.05)
        _apply_titles(
            fig,
            axes[1],
            resolved_style,
            title=r"Inter-Modal Gouy Phase Advance $\Delta\Phi(z_k, z_1)$",
        )
        _apply_axis_chrome(
            axes[1],
            resolved_style,
            xlabel="Predicted Gouy phase shift (rad)",
            ylabel="Measured phase shift (rad)",
            grid=True,
            grid_kwargs={"alpha": 0.3, "linestyle": "--"},
            legend=True,
            legend_kwargs={"loc": "upper left", "fontsize": 8.5},
        )
    else:
        w0_mean = float(np.mean(multiplane_report.source_waists))
        z_curve = np.linspace(
            max(0.0, float(np.min(multiplane_report.distances)) * 0.5),
            float(np.max(multiplane_report.distances)) * 1.1,
            200,
        )
        w_curve = w0_mean * np.sqrt(1.0 + np.square(z_curve / zr_mean))
        axes[1].plot(
            z_curve / zr_mean,
            w_curve / max(w0_mean, 1e-30),
            "k--",
            linewidth=1.5,
            label=r"Paraxial $w_0\sqrt{1+(z/z_{R,1})^2}$",
        )
        axes[1].plot(
            z_norm,
            multiplane_report.waists / max(w0_mean, 1e-30),
            "o",
            markersize=7,
            color="tab:blue",
            label="Fitted waist $w(z)$",
        )
        _apply_titles(
            fig, axes[1], resolved_style, title="Beam Diffraction Envelope $w(z)/w_0$"
        )
        _apply_axis_chrome(
            axes[1],
            resolved_style,
            xlabel=r"Propagation distance $z / z_{R,1}$",
            ylabel=r"Fitted beam radius $w(z) / w_{0,\mathrm{mean}}$",
            grid=True,
            grid_kwargs={"alpha": 0.3, "linestyle": "--"},
            legend=True,
            legend_kwargs={"loc": "upper left", "fontsize": 8.5},
        )

    default_suptitle = (
        f"Multi-Plane LG Propagation Invariance (max drift {multiplane_report.max_modal_power_drift * 100:.2f}%, "
        f"passed={multiplane_report.invariance_passed})"
    )
    _apply_titles(
        fig,
        None,
        resolved_style,
        suptitle=default_suptitle if title is None else title,
        suptitle_kwargs={"fontsize": 12},
    )
    fig.tight_layout()


__all__ = [
    "plot_lg_field_reconstruction",
    "plot_lg_modal_spectrum",
    "plot_lg_multiplane_invariance",
]
