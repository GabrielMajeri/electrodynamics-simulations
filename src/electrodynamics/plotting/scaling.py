from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from electrodynamics.io.serialization import load_json
from electrodynamics.plotting.style import (
    PlotStyle,
    _apply_axis_chrome,
    _apply_titles,
    _maybe_colorbar,
    _resolve_style,
    save_figure,
)


def plot_radiation_scaling_sweep(
    fig: Figure,
    x_values: np.ndarray,
    sim_series: dict[str, np.ndarray],
    paraxial_series: dict[str, np.ndarray] | None = None,
    hankel_series: dict[str, np.ndarray] | None = None,
    *,
    x_label: str = "Parameter",
    y_label: str = "Half-angle [mrad]",
    title: str | None = None,
    log_x: bool = True,
    log_y: bool = True,
    fit_annotation: str | None = None,
    style: PlotStyle | None = None,
) -> None:
    "Plots measured vs. paraxial and 1D Hankel radiation-cone scaling across a sweep."
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle=title)

    x_arr = np.asarray(x_values, dtype=np.float64)
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2"])

    for idx, (label, y_sim) in enumerate(sim_series.items()):
        color = colors[idx % len(colors)]
        ax.plot(
            x_arr,
            np.asarray(y_sim, dtype=np.float64),
            "o",
            color=color,
            markersize=6,
            label=f"{label} (sim)",
        )
        if paraxial_series is not None and label in paraxial_series:
            ax.plot(
                x_arr,
                np.asarray(paraxial_series[label], dtype=np.float64),
                "--",
                color=color,
                linewidth=1.5,
                label=f"{label} (paraxial)",
            )
        if hankel_series is not None and label in hankel_series:
            ax.plot(
                x_arr,
                np.asarray(hankel_series[label], dtype=np.float64),
                "-",
                color=color,
                linewidth=1.6,
                alpha=0.85,
                label=f"{label} (Hankel)",
            )

    if log_x and np.all(x_arr > 0.0):
        ax.set_xscale("log")
    if log_y and all(np.all(np.asarray(v) > 0.0) for v in sim_series.values()):
        ax.set_yscale("log")

    if fit_annotation and resolved_style.show_titles:
        ax.text(
            0.03,
            0.04,
            fit_annotation,
            transform=ax.transAxes,
            fontsize=8.5,
            verticalalignment="bottom",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )

    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel=x_label,
        ylabel=y_label,
        grid=True,
        grid_kwargs={"which": "both", "alpha": 0.35},
        legend=True,
        legend_kwargs={"fontsize": 8, "ncol": 2},
    )
    fig.tight_layout()


def plot_cone_radial_cross_section(
    fig: Figure,
    sim_angles_mrad: np.ndarray,
    sim_intensity: np.ndarray,
    sim_cdf: np.ndarray,
    *,
    paraxial_angles_mrad: np.ndarray | None = None,
    paraxial_intensity: np.ndarray | None = None,
    paraxial_cdf: np.ndarray | None = None,
    hankel_angles_mrad: np.ndarray | None = None,
    hankel_intensity: np.ndarray | None = None,
    hankel_cdf: np.ndarray | None = None,
    title: str | None = None,
    style: PlotStyle | None = None,
) -> None:
    "Plots normalized radial intensity (log scale) and cumulative encircled-energy CDF."
    resolved_style = _resolve_style(style)
    if resolved_style.show_titles and title:
        fig.suptitle(title)

    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    sim_ang = np.asarray(sim_angles_mrad, dtype=np.float64)
    sim_int = np.asarray(sim_intensity, dtype=np.float64)
    sim_peak = float(np.max(sim_int)) if np.max(sim_int) > 0.0 else 1.0
    ax1.semilogy(
        sim_ang,
        np.maximum(sim_int / sim_peak, 1e-8),
        "o-",
        linewidth=1.5,
        markersize=3.5,
        label="Simulation",
    )

    if paraxial_angles_mrad is not None and paraxial_intensity is not None:
        p_int = np.asarray(paraxial_intensity, dtype=np.float64)
        p_peak = float(np.max(p_int)) if np.max(p_int) > 0.0 else 1.0
        ax1.semilogy(
            np.asarray(paraxial_angles_mrad, dtype=np.float64),
            np.maximum(p_int / p_peak, 1e-8),
            "--",
            linewidth=1.5,
            label="Paraxial",
        )

    if hankel_angles_mrad is not None and hankel_intensity is not None:
        h_int = np.asarray(hankel_intensity, dtype=np.float64)
        h_peak = float(np.max(h_int)) if np.max(h_int) > 0.0 else 1.0
        ax1.semilogy(
            np.asarray(hankel_angles_mrad, dtype=np.float64),
            np.maximum(h_int / h_peak, 1e-8),
            "-",
            linewidth=1.6,
            alpha=0.85,
            label="1D Hankel",
        )

    ax1.set_ylim(1e-6, 1.8)
    _apply_titles(fig, ax1, resolved_style, title="Normalized Radial Intensity")
    _apply_axis_chrome(
        ax1,
        resolved_style,
        xlabel="Polar angle $\\theta$ [mrad]",
        ylabel="$I(\\theta) / I_{\\max}$",
        grid=True,
        grid_kwargs={"which": "both", "alpha": 0.35},
        legend=True,
    )

    ax2.plot(
        sim_ang,
        np.asarray(sim_cdf, dtype=np.float64),
        "o-",
        linewidth=1.5,
        markersize=3.5,
        label="Simulation",
    )
    if paraxial_angles_mrad is not None and paraxial_cdf is not None:
        ax2.plot(
            np.asarray(paraxial_angles_mrad, dtype=np.float64),
            np.asarray(paraxial_cdf, dtype=np.float64),
            "--",
            linewidth=1.5,
            label="Paraxial",
        )
    if hankel_angles_mrad is not None and hankel_cdf is not None:
        ax2.plot(
            np.asarray(hankel_angles_mrad, dtype=np.float64),
            np.asarray(hankel_cdf, dtype=np.float64),
            "-",
            linewidth=1.6,
            alpha=0.85,
            label="1D Hankel",
        )

    for level in (0.5, 0.9, 0.99):
        ax2.axhline(level, color="gray", linestyle=":", linewidth=0.9, alpha=0.75)

    ax2.set_ylim(0.0, 1.03)
    _apply_titles(fig, ax2, resolved_style, title="Encircled Energy CDF")
    _apply_axis_chrome(
        ax2,
        resolved_style,
        xlabel="Polar angle $\\theta$ [mrad]",
        ylabel="Encircled energy fraction $\\eta$",
        grid=True,
        grid_kwargs={"alpha": 0.35},
        legend=True,
    )
    fig.tight_layout()


def plot_detector_placement_nomogram(
    fig: Figure,
    gamma_values: np.ndarray,
    w0_lambda_values: np.ndarray,
    distance_m_grid: np.ndarray,
    aperture_mm_grid: np.ndarray,
    *,
    title: str | None = None,
    style: PlotStyle | None = None,
) -> None:
    "Plots 2-panel experimental detector distance [m] and aperture radius [mm] nomograms."
    resolved_style = _resolve_style(style)
    if resolved_style.show_titles and title:
        fig.suptitle(title)

    g_arr = np.asarray(gamma_values, dtype=np.float64)
    w_arr = np.asarray(w0_lambda_values, dtype=np.float64)
    dist_arr = np.asarray(distance_m_grid, dtype=np.float64)
    ap_arr = np.asarray(aperture_mm_grid, dtype=np.float64)
    G, W = np.meshgrid(g_arr, w_arr, indexing="ij")

    ax1 = fig.add_subplot(1, 2, 1)
    mesh1 = ax1.pcolormesh(
        G,
        W,
        np.maximum(dist_arr, 1e-12),
        shading="auto",
        norm=LogNorm(
            vmin=max(float(np.min(dist_arr)), 1e-12),
            vmax=max(float(np.max(dist_arr)), 1e-11),
        ),
        rasterized=True,
    )
    _maybe_colorbar(fig, mesh1, resolved_style, ax=ax1, label="$R_{\\det}$ [m]")
    if np.all(g_arr > 0.0):
        ax1.set_xscale("log")
    if np.all(w_arr > 0.0):
        ax1.set_yscale("log")
    _apply_titles(fig, ax1, resolved_style, title="Far-Field Detector Distance")
    _apply_axis_chrome(
        ax1,
        resolved_style,
        xlabel="Lorentz factor $\\gamma$",
        ylabel="Laser waist $w_0 / \\lambda_0$",
        grid=False,
    )

    ax2 = fig.add_subplot(1, 2, 2)
    mesh2 = ax2.pcolormesh(
        G,
        W,
        np.maximum(ap_arr, 1e-12),
        shading="auto",
        norm=LogNorm(
            vmin=max(float(np.min(ap_arr)), 1e-12),
            vmax=max(float(np.max(ap_arr)), 1e-11),
        ),
        rasterized=True,
    )
    _maybe_colorbar(fig, mesh2, resolved_style, ax=ax2, label="$R_{\\mathrm{ap}}$ [mm]")
    if np.all(g_arr > 0.0):
        ax2.set_xscale("log")
    if np.all(w_arr > 0.0):
        ax2.set_yscale("log")
    _apply_titles(fig, ax2, resolved_style, title="Required Aperture Radius")
    _apply_axis_chrome(
        ax2,
        resolved_style,
        xlabel="Lorentz factor $\\gamma$",
        ylabel="Laser waist $w_0 / \\lambda_0$",
        grid=False,
    )
    fig.tight_layout()


from dataclasses import dataclass


@dataclass(frozen=True)
class EffectiveIntensityPlotData:
    """Self-contained array/metadata bundle for plotting incoming laser profiles
    and electron-perceived intensity distributions on a uniform flat disk.
    """

    mode_label: str
    waist_radius: float
    beam_radius_at_z: float
    disk_radius: float
    z_over_zr: float
    a_0: float
    peak_a_rms: float
    peak_intensity_w_cm2: float
    num_electrons: int
    sampling_method: str

    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_intensity_rel: np.ndarray

    radial_r: np.ndarray
    radial_intensity_rel: np.ndarray
    radial_a_rms: np.ndarray
    ring_peak_radii: np.ndarray
    ring_peak_intensities_rel: np.ndarray
    null_radii: np.ndarray

    electron_positions_3d: np.ndarray
    electron_intensity_rel: np.ndarray
    electron_a_rms: np.ndarray

    continuum_quad_intensity_rel: np.ndarray
    continuum_quad_a_rms: np.ndarray
    continuum_cdf_intensity_rel: np.ndarray
    continuum_cdf_prob: np.ndarray

    mean_rel: float
    median_rel: float
    rms_a_eff: float
    frac_below_010: float
    frac_above_050: float


def _style_twin_axis(
    ax_twin: Axes, style: PlotStyle, *, ylabel: str | None = None
) -> None:
    if style.show_axis_labels and ylabel is not None:
        ax_twin.set_ylabel(ylabel)
    if not style.show_ticks:
        ax_twin.set_yticks([])


def _draw_beam_2d_panel(
    fig: Figure,
    ax: Axes,
    data: EffectiveIntensityPlotData,
    style: PlotStyle,
    *,
    title: str,
) -> None:
    w_0 = data.waist_radius
    x_norm = data.grid_x / w_0
    y_norm = data.grid_y / w_0
    mesh = ax.pcolormesh(
        x_norm,
        y_norm,
        data.grid_intensity_rel,
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
        shading="auto",
        rasterized=True,
    )
    r_disk_w0 = data.disk_radius / w_0
    disk_circle = Circle(
        (0.0, 0.0),
        r_disk_w0,
        fill=False,
        edgecolor="cyan",
        linestyle="--",
        linewidth=1.5,
        label=rf"Electron disk ($R = {r_disk_w0:.2f}\,w_0$)",
    )
    ax.add_patch(disk_circle)
    ax.set_aspect(1)
    _maybe_colorbar(fig, mesh, style, ax=ax, label=r"$I / I_{\max}$")
    _apply_titles(fig, ax, style, title=title)
    _apply_axis_chrome(
        ax,
        style,
        xlabel=r"$x / w_0$",
        ylabel=r"$y / w_0$",
        grid=False,
        legend=True,
        legend_kwargs={"loc": "upper right", "fontsize": 8.0, "framealpha": 0.85},
    )


def _draw_radial_profile_panel(
    fig: Figure,
    ax: Axes,
    data: EffectiveIntensityPlotData,
    style: PlotStyle,
    *,
    title: str,
    show_area_weight: bool = True,
) -> None:
    w_0 = data.waist_radius
    r_w0 = data.radial_r / w_0
    r_disk_w0 = data.disk_radius / w_0

    ax.plot(
        r_w0,
        data.radial_intensity_rel,
        color="#1f77b4",
        linewidth=1.8,
        label=r"Intensity $I(r)/I_{\max}$",
    )
    in_disk_mask = r_w0 <= r_disk_w0
    ax.fill_between(
        r_w0[in_disk_mask],
        0.0,
        data.radial_intensity_rel[in_disk_mask],
        color="#1f77b4",
        alpha=0.14,
    )

    if len(data.ring_peak_radii) > 0:
        peak_r_w0 = data.ring_peak_radii / w_0
        in_view = peak_r_w0 <= float(r_w0[-1])
        if np.any(in_view):
            ax.scatter(
                peak_r_w0[in_view],
                data.ring_peak_intensities_rel[in_view],
                color="#2ca02c",
                marker="o",
                s=36,
                zorder=5,
                label="Ring peaks",
            )

    if len(data.null_radii) > 0:
        null_r_w0 = data.null_radii / w_0
        in_view = null_r_w0 <= float(r_w0[-1])
        if np.any(in_view):
            ax.scatter(
                null_r_w0[in_view],
                np.zeros(int(np.sum(in_view)), dtype=np.float64),
                facecolor="white",
                edgecolor="#d62728",
                linewidth=1.4,
                marker="o",
                s=40,
                zorder=5,
                label="Nulls / valleys",
            )

    ax.axvline(
        r_disk_w0,
        color="black",
        linestyle="--",
        linewidth=1.3,
        label=rf"Disk edge ($R={r_disk_w0:.2f}\,w_0$)",
    )
    ax.set_xlim(0.0, float(r_w0[-1]))
    ax.set_ylim(-0.02, 1.08)

    if show_area_weight:
        ax_twin = ax.twinx()
        area_pdf = np.where(r_w0 <= r_disk_w0, 2.0 * r_w0 / (r_disk_w0**2), 0.0)
        ax_twin.plot(
            r_w0,
            area_pdf,
            color="#ff7f0e",
            linestyle="-.",
            linewidth=1.4,
            label=r"Disk area PDF $p(r/w_0)$",
        )
        ax_twin.set_ylim(0.0, max(float(np.max(area_pdf)) * 1.15, 0.1))
        _style_twin_axis(
            ax_twin,
            style,
            ylabel=r"Uniform disk radial PDF $p(r/w_0)$",
        )
    else:
        ax_twin = ax.twinx()
        ax_twin.plot(
            r_w0,
            data.radial_a_rms,
            color="#9467bd",
            linestyle=":",
            linewidth=1.5,
            label=r"Local $a_{\mathrm{rms}}(r)$",
        )
        ax_twin.set_ylim(0.0, max(data.peak_a_rms * 1.08, 1e-6))
        _style_twin_axis(ax_twin, style, ylabel=r"Local $a_{\mathrm{rms}}(r)$")

    if style.show_legend:
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_twin.get_legend_handles_labels()
        leg = ax_twin.legend(
            h1 + h2,
            l1 + l2,
            loc="upper right",
            fontsize=7.8,
            framealpha=0.96,
        )
        leg.set_zorder(20)

    _apply_titles(fig, ax, style, title=title)
    _apply_axis_chrome(
        ax,
        style,
        xlabel=r"$r / w_0$",
        ylabel=r"$I(r) / I_{\max}$",
        grid=True,
        grid_kwargs={"alpha": 0.35},
        legend=False,
    )


def _draw_intensity_histogram_panel(
    fig: Figure,
    ax: Axes,
    data: EffectiveIntensityPlotData,
    style: PlotStyle,
    *,
    num_bins: int = 60,
    title: str = "Distribution of Perceived Intensities",
) -> None:
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float64)
    ax.hist(
        data.electron_intensity_rel,
        bins=bin_edges.tolist(),
        density=True,
        color="#2b6cb0",
        alpha=0.62,
        edgecolor="white",
        linewidth=0.4,
        label=f"Sampled ($N={data.num_electrons:,}$)",
    )
    exact_hist, _ = np.histogram(
        data.continuum_quad_intensity_rel, bins=bin_edges, density=True
    )
    ax.stairs(
        exact_hist,
        bin_edges,
        color="black",
        linewidth=1.5,
        label="Exact continuum",
    )
    ax.axvline(
        data.mean_rel,
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=f"Mean = {data.mean_rel:.3f}",
    )
    ax.axvline(
        data.median_rel,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.6,
        label=f"Median = {data.median_rel:.3f}",
    )
    ax.axvspan(
        0.0,
        0.10,
        color="#d62728",
        alpha=0.07,
        label=f"Valleys (<10%): {data.frac_below_010 * 100.0:.1f}%",
    )
    ax.set_xlim(0.0, 1.0)
    _apply_titles(fig, ax, style, title=title)
    _apply_axis_chrome(
        ax,
        style,
        xlabel=r"Normalized perceived intensity $I / I_{\max}$",
        ylabel="Probability density",
        grid=True,
        grid_kwargs={"alpha": 0.35},
        legend=True,
        legend_kwargs={"loc": "upper right", "fontsize": 7.8, "framealpha": 0.9},
    )


def plot_effective_intensity_overview(
    fig: Figure,
    data: EffectiveIntensityPlotData,
    *,
    num_bins: int = 60,
    max_scatter_points: int = 15_000,
    style: PlotStyle | None = None,
) -> None:
    """Plots a 2x2 overview of the incoming laser profile and the distribution of
    effective laser intensities experienced by electrons on a flat uniform disk.
    """
    resolved_style = _resolve_style(style)
    if resolved_style.show_titles:
        fig.suptitle(
            f"{data.mode_label} laser profile & electron-perceived intensity on uniform disk "
            rf"($R_{{\mathrm{{disk}}}} = {data.disk_radius / data.waist_radius:.2f}\,w_0$, "
            rf"$z = {data.z_over_zr:.2f}\,z_R$)",
            fontsize=12.5,
        )

    ax_beam = fig.add_subplot(2, 2, 1)
    _draw_beam_2d_panel(
        fig,
        ax_beam,
        data,
        resolved_style,
        title="Incoming laser intensity profile",
    )

    ax_rad = fig.add_subplot(2, 2, 2)
    _draw_radial_profile_panel(
        fig,
        ax_rad,
        data,
        resolved_style,
        title="Radial profile & covered disk area",
        show_area_weight=True,
    )

    ax_disk = fig.add_subplot(2, 2, 3)
    pos = data.electron_positions_3d
    vals = data.electron_intensity_rel
    if len(pos) > max_scatter_points:
        step_idx = np.linspace(0, len(pos) - 1, max_scatter_points, dtype=int)
        pos_plot = pos[step_idx]
        vals_plot = vals[step_idx]
    else:
        pos_plot = pos
        vals_plot = vals

    w_0 = data.waist_radius
    r_disk_w0 = data.disk_radius / w_0
    sc = ax_disk.scatter(
        pos_plot[:, 0] / w_0,
        pos_plot[:, 1] / w_0,
        c=vals_plot,
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
        s=4,
        alpha=0.88,
        rasterized=True,
    )
    ax_disk.add_patch(
        Circle(
            (0.0, 0.0),
            r_disk_w0,
            fill=False,
            edgecolor="cyan",
            linestyle="--",
            linewidth=1.3,
        )
    )
    lim = 1.08 * r_disk_w0
    ax_disk.set_xlim(-lim, lim)
    ax_disk.set_ylim(-lim, lim)
    ax_disk.set_aspect(1)
    _maybe_colorbar(
        fig, sc, resolved_style, ax=ax_disk, label=r"Perceived $I / I_{\max}$"
    )
    _apply_titles(
        fig,
        ax_disk,
        resolved_style,
        title="Electrons in disk (colored by perceived intensity)",
    )
    _apply_axis_chrome(
        ax_disk,
        resolved_style,
        xlabel=r"$x / w_0$",
        ylabel=r"$y / w_0$",
        grid=True,
        grid_kwargs={"alpha": 0.25},
    )

    ax_hist = fig.add_subplot(2, 2, 4)
    _draw_intensity_histogram_panel(
        fig,
        ax_hist,
        data,
        resolved_style,
        num_bins=num_bins,
        title="Histogram of electrons' perceived laser intensities",
    )

    fig.tight_layout()


def plot_incoming_laser_profile(
    fig: Figure,
    data: EffectiveIntensityPlotData,
    *,
    style: PlotStyle | None = None,
) -> None:
    """Plots the incoming laser transverse 2D intensity and 1D radial profile."""
    resolved_style = _resolve_style(style)
    if resolved_style.show_titles:
        fig.suptitle(
            f"Incoming {data.mode_label} Beam Profile "
            rf"($a_0 = {data.a_0:.3g}$, $I_{{\max}} = {data.peak_intensity_w_cm2:.2e}\,\mathrm{{W/cm^2}}$)",
            fontsize=12.0,
        )

    ax_2d = fig.add_subplot(1, 2, 1)
    _draw_beam_2d_panel(
        fig,
        ax_2d,
        data,
        resolved_style,
        title=rf"Transverse Profile at $z = {data.z_over_zr:.2f}\,z_R$",
    )

    ax_1d = fig.add_subplot(1, 2, 2)
    _draw_radial_profile_panel(
        fig,
        ax_1d,
        data,
        resolved_style,
        title=r"Radial Intensity & Local $a_{\mathrm{rms}}(r)$",
        show_area_weight=False,
    )
    fig.tight_layout()


def plot_electron_intensity_distribution(
    fig: Figure,
    data: EffectiveIntensityPlotData,
    *,
    num_bins: int = 60,
    style: PlotStyle | None = None,
) -> None:
    """Plots the histogram of perceived intensities, effective $a_{\\mathrm{rms}}$ distribution,
    and cumulative distribution function (CDF) for electrons on the flat disk.
    """
    resolved_style = _resolve_style(style)
    if resolved_style.show_titles:
        fig.suptitle(
            f"Electron-Experienced Laser Intensity Distribution — {data.mode_label} "
            rf"($R_{{\mathrm{{disk}}}} = {data.disk_radius / data.waist_radius:.2f}\,w_0$, $N = {data.num_electrons:,}$)",
            fontsize=12.0,
        )

    ax_int = fig.add_subplot(1, 3, 1)
    _draw_intensity_histogram_panel(
        fig,
        ax_int,
        data,
        resolved_style,
        num_bins=num_bins,
        title=r"Normalized Intensity $I / I_{\max}$",
    )

    ax_arms = fig.add_subplot(1, 3, 2)
    max_a = max(data.peak_a_rms, float(np.max(data.electron_a_rms)), 1e-12)
    a_edges = np.linspace(0.0, max_a, num_bins + 1, dtype=np.float64)
    ax_arms.hist(
        data.electron_a_rms,
        bins=a_edges.tolist(),
        density=True,
        color="#6b46c1",
        alpha=0.62,
        edgecolor="white",
        linewidth=0.4,
        label="Sampled electrons",
    )
    exact_a_hist, _ = np.histogram(
        data.continuum_quad_a_rms, bins=a_edges, density=True
    )
    ax_arms.stairs(
        exact_a_hist,
        a_edges,
        color="black",
        linewidth=1.5,
        label="Exact continuum",
    )
    ax_arms.axvline(
        data.rms_a_eff,
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=rf"RMS $a_{{\mathrm{{eff}}}} = {data.rms_a_eff:.4f}$",
    )
    ax_arms.axvline(
        data.peak_a_rms,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.5,
        label=rf"Peak $a_{{\mathrm{{rms}}}} = {data.peak_a_rms:.4f}$",
    )
    ax_arms.set_xlim(0.0, max_a * 1.02)
    _apply_titles(
        fig,
        ax_arms,
        resolved_style,
        title=r"Effective Field Amplitude $a_{\mathrm{rms}}$",
    )
    _apply_axis_chrome(
        ax_arms,
        resolved_style,
        xlabel=r"Perceived $a_{\mathrm{rms}}$",
        ylabel="Probability density",
        grid=True,
        grid_kwargs={"alpha": 0.35},
        legend=True,
        legend_kwargs={"loc": "upper right", "fontsize": 7.8, "framealpha": 0.9},
    )

    ax_cdf = fig.add_subplot(1, 3, 3)
    sorted_emp = np.sort(data.electron_intensity_rel)
    emp_prob = (np.arange(len(sorted_emp), dtype=np.float64) + 0.5) / len(sorted_emp)
    if len(sorted_emp) > 1024:
        idx_sub = np.linspace(0, len(sorted_emp) - 1, 1024, dtype=int)
        sorted_emp = sorted_emp[idx_sub]
        emp_prob = emp_prob[idx_sub]
    ax_cdf.plot(
        sorted_emp,
        emp_prob,
        color="#1f77b4",
        linewidth=1.6,
        alpha=0.85,
        label="Sampled CDF",
    )
    ax_cdf.plot(
        data.continuum_cdf_intensity_rel,
        data.continuum_cdf_prob,
        color="black",
        linestyle="--",
        linewidth=1.3,
        label="Exact continuum CDF",
    )
    ax_cdf.axvline(
        0.10,
        color="#d62728",
        linestyle=":",
        linewidth=1.2,
        label=f"$I < 0.10 I_{{\\max}}$: {data.frac_below_010 * 100.0:.1f}%",
    )
    ax_cdf.axvline(
        0.50,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.2,
        label=f"$I \\geq 0.50 I_{{\\max}}$: {data.frac_above_050 * 100.0:.1f}%",
    )
    ax_cdf.set_xlim(0.0, 1.0)
    ax_cdf.set_ylim(0.0, 1.02)
    _apply_titles(fig, ax_cdf, resolved_style, title="Cumulative Distribution (CDF)")
    _apply_axis_chrome(
        ax_cdf,
        resolved_style,
        xlabel=r"Normalized perceived intensity $I / I_{\max}$",
        ylabel=r"$P(I_{\mathrm{perceived}} \leq I)$",
        grid=True,
        grid_kwargs={"alpha": 0.35},
        legend=True,
        legend_kwargs={"loc": "lower right", "fontsize": 7.8, "framealpha": 0.9},
    )

    fig.tight_layout()


def plot_effective_intensity_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
    *,
    num_bins: int = 60,
) -> list[Path]:
    """Generates incoming laser profile and electron intensity distribution plots
    from a saved ``effective_laser_intensity`` run directory.
    """
    resolved_style = _resolve_style(style)
    out_dir = run_dir if output_dir is None else output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = load_json(run_dir / "effective_intensity_summary.json")

    is_lg = summary["beam_type"] == "laguerre-gauss"
    mode_label = (
        f"LG(p={summary['radial_index']}, l={summary['azimuthal_index']})"
        if is_lg
        else "Gaussian"
    )
    sampled = summary["sampled_stats"]

    with np.load(run_dir / "effective_intensity_data.npz") as arrays:
        plot_data = EffectiveIntensityPlotData(
            mode_label=mode_label,
            waist_radius=float(summary["waist_radius_au"]),
            beam_radius_at_z=float(summary["beam_radius_at_z_au"]),
            disk_radius=float(summary["disk_radius_au"]),
            z_over_zr=float(summary["z_position_zr"]),
            a_0=float(summary["a_0"]),
            peak_a_rms=float(summary["peak_a_rms"]),
            peak_intensity_w_cm2=float(summary["peak_intensity_w_cm2"]),
            num_electrons=int(summary["num_electrons"]),
            sampling_method=str(summary["sampling_method"]),
            grid_x=np.asarray(arrays["grid_x"]),
            grid_y=np.asarray(arrays["grid_y"]),
            grid_intensity_rel=np.asarray(arrays["grid_intensity_rel"]),
            radial_r=np.asarray(arrays["radial_profile_r"]),
            radial_intensity_rel=np.asarray(arrays["radial_profile_intensity_rel"]),
            radial_a_rms=np.asarray(arrays["radial_profile_a_rms"]),
            ring_peak_radii=np.asarray(arrays["ring_peak_radii"]),
            ring_peak_intensities_rel=np.asarray(arrays["ring_peak_intensities_rel"]),
            null_radii=np.asarray(arrays["null_radii"]),
            electron_positions_3d=np.asarray(arrays["electron_positions_3d"]),
            electron_intensity_rel=np.asarray(arrays["electron_intensity_rel"]),
            electron_a_rms=np.asarray(arrays["electron_a_rms"]),
            continuum_quad_intensity_rel=np.asarray(
                arrays["continuum_quad_intensity_rel"]
            ),
            continuum_quad_a_rms=np.asarray(arrays["continuum_quad_a_rms"]),
            continuum_cdf_intensity_rel=np.asarray(
                arrays["continuum_cdf_intensity_rel"]
            ),
            continuum_cdf_prob=np.asarray(arrays["continuum_cdf_prob"]),
            mean_rel=float(sampled["mean_rel"]),
            median_rel=float(sampled["percentiles_rel"]["p50"]),
            rms_a_eff=float(sampled["rms_a_eff"]),
            frac_below_010=float(sampled["frac_below_010"]),
            frac_above_050=float(sampled["frac_above_050"]),
        )

    generated: list[Path] = []

    fig_overview = plt.figure(figsize=(12.5, 10.5), dpi=200)
    plot_effective_intensity_overview(
        fig_overview, plot_data, num_bins=num_bins, style=resolved_style
    )
    overview_stem = out_dir / "effective_laser_intensity_overview"
    save_figure(fig_overview, overview_stem, formats=resolved_style.formats)
    generated.append(overview_stem)

    fig_beam = plt.figure(figsize=(12.0, 5.0), dpi=200)
    plot_incoming_laser_profile(fig_beam, plot_data, style=resolved_style)
    beam_stem = out_dir / "laser_beam_profile"
    save_figure(fig_beam, beam_stem, formats=resolved_style.formats)
    generated.append(beam_stem)

    fig_hist = plt.figure(figsize=(15.5, 4.8), dpi=200)
    plot_electron_intensity_distribution(
        fig_hist, plot_data, num_bins=num_bins, style=resolved_style
    )
    hist_stem = out_dir / "electron_intensity_distribution"
    save_figure(fig_hist, hist_stem, formats=resolved_style.formats)
    generated.append(hist_stem)

    return generated
