from collections.abc import Sequence
from dataclasses import dataclass
from math import cos, sin
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D, proj3d

from electrodynamics.angular_momentum import (
    compute_oam_tilt_angle_chen,
    compute_particle_angular_momentum_z,
    integrate_detector_oam_spectral_density,
)
from electrodynamics.constants import ELECTRON_REST_ENERGY_MEV, SPEED_OF_LIGHT
from electrodynamics.detector import (
    AnyDetectorParameters,
    DiskDetectorParameters,
    compute_detector_area_weights,
    compute_disk_radial_quadrature,
)

if TYPE_CHECKING:
    from electrodynamics.integrate import SnapshotData


@dataclass(frozen=True)
class PlotStyle:
    "Configuration controlling optional chrome and output formats on generated figures."

    show_titles: bool = True
    show_axis_labels: bool = True
    show_colorbar: bool = True
    show_grid: bool = True
    show_legend: bool = True
    show_ticks: bool = True
    formats: tuple[str, ...] = ("pdf",)


def parse_plot_formats(formats: str) -> tuple[str, ...]:
    "Parses a comma-separated list of Matplotlib output extensions (e.g. `'pdf,png'`)."
    parsed = tuple(
        cleaned
        for ext in formats.split(",")
        if (cleaned := ext.strip().lstrip(".").lower())
    )
    if not parsed:
        raise ValueError(
            "At least one plot output format must be specified (e.g. 'pdf' or 'pdf,png')."
        )
    return parsed


def build_plot_style(
    titles: bool = True,
    axis_labels: bool = True,
    colorbar: bool = True,
    grid: bool = True,
    legend: bool = True,
    ticks: bool = True,
    formats: str | Sequence[str] = "pdf",
) -> PlotStyle:
    "Constructs a `PlotStyle` from CLI/API options."
    resolved_formats = (
        parse_plot_formats(formats)
        if isinstance(formats, str)
        else tuple(
            cleaned for ext in formats if (cleaned := ext.strip().lstrip(".").lower())
        )
    )
    if not resolved_formats:
        raise ValueError("At least one plot output format must be specified.")
    return PlotStyle(
        show_titles=titles,
        show_axis_labels=axis_labels,
        show_colorbar=colorbar,
        show_grid=grid,
        show_legend=legend,
        show_ticks=ticks,
        formats=resolved_formats,
    )


def _resolve_style(style: PlotStyle | None) -> PlotStyle:
    return PlotStyle() if style is None else style


def _apply_titles(
    fig: Figure,
    ax: Axes | None,
    style: PlotStyle,
    *,
    title: str | None = None,
    suptitle: str | None = None,
    title_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
) -> None:
    if not style.show_titles:
        return
    if suptitle:
        fig.suptitle(suptitle, **(suptitle_kwargs or {}))
    if ax is not None and title:
        ax.set_title(title, **(title_kwargs or {}))


def _apply_axis_chrome(
    ax: Axes,
    style: PlotStyle,
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    zlabel: str | None = None,
    grid: bool = False,
    grid_kwargs: dict[str, Any] | None = None,
    legend: bool = False,
    legend_kwargs: dict[str, Any] | None = None,
) -> None:
    if style.show_axis_labels:
        if xlabel is not None:
            ax.set_xlabel(xlabel)
        if ylabel is not None:
            ax.set_ylabel(ylabel)
        if zlabel is not None and isinstance(ax, Axes3D):
            ax.set_zlabel(zlabel)

    if grid and style.show_grid:
        ax.grid(True, **(grid_kwargs or {}))

    if legend and style.show_legend:
        ax.legend(**(legend_kwargs or {}))

    if not style.show_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
        if isinstance(ax, Axes3D):
            ax.set_zticks([])  # pyright: ignore[reportCallIssue]


def _maybe_colorbar(
    fig: Figure, mappable: Any, style: PlotStyle, **kwargs: Any
) -> Colorbar | None:
    if not style.show_colorbar:
        return None
    cbar_kwargs = dict(kwargs)
    if not style.show_axis_labels and "label" in cbar_kwargs:
        cbar_kwargs["label"] = ""
    return fig.colorbar(mappable, **cbar_kwargs)


def save_figure(
    fig: Figure,
    stem: Path,
    formats: Sequence[str] = ("pdf",),
    close: bool = True,
) -> None:
    "Saves `fig` to `{stem}.{ext}` for each extension in `formats` and optionally closes it."
    for ext in formats:
        fig.savefig(Path(f"{stem}.{ext}"))
    if close:
        plt.close(fig)


class Arrow3D(FancyArrowPatch):
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        assert isinstance(self.axes, Axes3D), (
            "Arrow3D class should only be used with a 3D axes object"
        )
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))

        return np.min(zs)


def plot_particle_positions(
    fig: Figure,
    positions: np.ndarray,
    style: PlotStyle | None = None,
) -> None:
    resolved_style = _resolve_style(style)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=3)  # pyright: ignore[reportArgumentType]
    _apply_axis_chrome(
        ax1,
        resolved_style,
        xlabel="$x$",
        ylabel="$y$",
        zlabel="$z$",
        grid=False,
    )

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(positions[:, 0], positions[:, 1], s=3)
    ax2.set_aspect(1.0)
    _apply_axis_chrome(
        ax2,
        resolved_style,
        xlabel="$x$",
        ylabel="$y$",
        grid=True,
    )


def plot_experimental_setup(
    fig: Figure,
    positions: np.ndarray,
    momenta: np.ndarray,
    detector_parameters: AnyDetectorParameters,
    detector_positions: np.ndarray,
    style: PlotStyle | None = None,
) -> None:
    resolved_style = _resolve_style(style)
    assert len(positions) == len(momenta), (
        "Positions and momenta arrays should correspond to the same number of particles"
    )
    num_particles = len(positions)
    if num_particles > 1024:
        # Sample a subset of the initial particle bunch
        sample_indices = np.arange(1024)
        positions = positions[sample_indices]
        momenta = momenta[sample_indices]

    assert positions.shape[-1] in (3, 4), (
        "Positions should be an array of 3-vectors or 4-vectors"
    )
    if positions.shape[-1] == 4:
        positions = positions[:, 1:4]

    assert momenta.shape[-1] in (3, 4), (
        "Momenta should be an array of 3-vectors or 4-vectors"
    )
    if momenta.shape[-1] == 4:
        momenta = momenta[:, 1:4]

    _apply_titles(fig, None, resolved_style, suptitle="Experimental setup")

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    _apply_titles(fig, ax1, resolved_style, title="Initial positions and momenta")

    ax1.scatter3D(positions[:, 0], positions[:, 1], positions[:, 2], s=3)  # pyright: ignore[reportArgumentType]

    ax1.quiver(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        momenta[:, 0],
        momenta[:, 1],
        momenta[:, 2],
        linewidth=1,
        length=5,
        normalize=True,
        color="orange",
    )
    _apply_axis_chrome(ax1, resolved_style, grid=False)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d", computed_zorder=False)
    _apply_titles(fig, ax2, resolved_style, title="Detector, laser beam and particles")

    ax2.scatter3D(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],  # pyright: ignore[reportArgumentType]
        s=3,
        rasterized=True,
    )

    detector_grid = detector_parameters.reshape_to_grid(detector_positions)
    if isinstance(detector_parameters, DiskDetectorParameters):
        detector_grid = np.concatenate([detector_grid, detector_grid[:, :1, :]], axis=1)

    ax2.plot_surface(
        detector_grid[:, :, 0],
        detector_grid[:, :, 1],
        detector_grid[:, :, 2],
        edgecolor="royalblue",
        lw=0.5,
        alpha=0.3,
        zorder=1,
        rasterized=True,
    )

    detector_z = detector_positions[0, 2]
    laser_beam_direction_arrow = Arrow3D(
        (0, 0),
        (0, 0),
        (detector_z * 0.75, detector_z * 0.25),
        color="red",
        lw=3,
        arrowstyle="-|>",
        mutation_scale=10,
        zorder=5,
    )
    ax2.add_artist(laser_beam_direction_arrow)
    _apply_axis_chrome(ax2, resolved_style, grid=False)


def _plot_normalized_transverse_distribution(
    fig: Figure,
    initial_positions: np.ndarray,
    waist_radius: float,
    values: np.ndarray,
    title: str,
    with_title: bool = True,
    style: PlotStyle | None = None,
) -> None:
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()

    if with_title:
        _apply_titles(fig, ax, resolved_style, title=title)

    max_abs = np.abs(values).max()
    if max_abs > 0:
        values = values / max_abs

    masked_values = np.ma.masked_where(np.abs(values) < 1e-2, values)
    masked_positions = np.ma.masked_array(
        initial_positions,
        mask=np.repeat(np.ma.getmaskarray(masked_values).reshape(-1, 1), 3, axis=1),
    )

    compressed_values = np.ma.compress_nd(masked_values, axis=0)
    compressed_positions = np.ma.compress_nd(masked_positions, axis=0)

    p = ax.scatter(
        compressed_positions[:, 0] / waist_radius,
        compressed_positions[:, 1] / waist_radius,
        c=compressed_values,
        cmap="bwr",
        s=3,
        rasterized=True,
    )

    _maybe_colorbar(fig, p, resolved_style, ax=ax)

    ax.set_aspect(1)
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="$x/w_0$",
        ylabel="$y/w_0$",
        grid=True,
    )
    fig.tight_layout()


def plot_final_momentum_distribution(
    fig: Figure,
    initial_positions: np.ndarray,
    waist_radius: float,
    momenta: np.ndarray,
    with_title: bool = True,
    style: PlotStyle | None = None,
) -> None:
    _plot_normalized_transverse_distribution(
        fig,
        initial_positions,
        waist_radius,
        momenta,
        title="Normalized $z$ momentum distribution",
        with_title=with_title,
        style=style,
    )


def plot_angular_momentum_distribution(
    fig: Figure,
    initial_positions: np.ndarray,
    waist_radius: float,
    momenta: np.ndarray,
    with_title: bool = True,
    style: PlotStyle | None = None,
) -> None:
    _plot_normalized_transverse_distribution(
        fig,
        initial_positions,
        waist_radius,
        momenta,
        title="Normalized angular momentum distribution",
        with_title=with_title,
        style=style,
    )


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

        ax: Axes = axes[row, column]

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


def plot_microbunching_spatial_distribution(
    fig: Figure,
    positions: np.ndarray,
    laser_wavelength: float,
    fiber_radius: float,
    fiber_length: float,
    title: str = "Electron bunch spatial distribution",
    style: PlotStyle | None = None,
) -> None:
    """Plots the spatial distribution of electrons showing periodic microbunching
    along the laser propagation axis (z) and radial confinement (r).
    """
    resolved_style = _resolve_style(style)
    if positions.shape[-1] == 4:
        x, y, z = positions[:, 1], positions[:, 2], positions[:, 3]
    else:
        x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]

    r = np.hypot(x, y)
    z_norm = z / laser_wavelength
    r_norm = r / laser_wavelength

    fig.set_size_inches(10, 4.5)
    axes = fig.subplots(1, 2)
    _apply_titles(fig, None, resolved_style, suptitle=title)

    ax0: Axes = axes[0]
    _apply_titles(fig, ax0, resolved_style, title="Electron positions $(z, r)$")
    fiber_z = [
        0,
        fiber_length / laser_wavelength,
        fiber_length / laser_wavelength,
        0,
        0,
    ]
    fiber_r = [
        0,
        0,
        fiber_radius / laser_wavelength,
        fiber_radius / laser_wavelength,
        0,
    ]
    ax0.plot(fiber_z, fiber_r, color="green", linestyle="--", label="Nanofiber outline")
    ax0.scatter(z_norm, r_norm, s=4, alpha=0.6, color="red", label="Electrons")
    _apply_axis_chrome(
        ax0,
        resolved_style,
        xlabel="$z / \\lambda_0$",
        ylabel="$r / \\lambda_0$",
        grid=True,
        legend=True,
        legend_kwargs={"loc": "upper right"},
    )

    ax1: Axes = axes[1]
    _apply_titles(fig, ax1, resolved_style, title="Longitudinal density $dN/dz$")
    z_min, z_max = z_norm.min(), z_norm.max()
    num_bins = max(30, int((z_max - z_min) * 15)) if z_max > z_min else 50
    ax1.hist(z_norm, bins=num_bins, color="royalblue", edgecolor="black", alpha=0.7)
    _apply_axis_chrome(
        ax1,
        resolved_style,
        xlabel="$z / \\lambda_0$",
        ylabel="Electron count",
        grid=True,
    )

    fig.tight_layout()


def plot_bunch_phase_space(
    fig: Figure,
    positions: np.ndarray,
    momenta: np.ndarray,
    laser_wavelength: float,
    title: str = "Longitudinal phase space $(z, p_z)$",
    style: PlotStyle | None = None,
) -> None:
    """Plots longitudinal phase-space (z, p_z) showing electron phase-locking."""
    resolved_style = _resolve_style(style)
    z = positions[:, 3] if positions.shape[-1] == 4 else positions[:, 2]
    pz = momenta[:, 3] if momenta.shape[-1] == 4 else momenta[:, 2]

    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle=title)

    scatter = ax.scatter(
        z / laser_wavelength,
        pz / SPEED_OF_LIGHT,
        s=4,
        c=momenta[:, 0] / SPEED_OF_LIGHT,
        cmap="plasma",
        alpha=0.7,
    )
    _maybe_colorbar(
        fig, scatter, resolved_style, ax=ax, label="Relativistic factor $\\gamma$"
    )

    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="$z / \\lambda_0$",
        ylabel="$p_z / (m_e c)$",
        grid=True,
    )
    fig.tight_layout()


def plot_transverse_bunch_profile(
    fig: Figure,
    positions: np.ndarray,
    laser_wavelength: float,
    waist_radius: float,
    title: str = "Transverse electron distribution",
    style: PlotStyle | None = None,
) -> None:
    """Plots transverse distribution (x, y) showing doughnut / disk profile."""
    resolved_style = _resolve_style(style)
    x = positions[:, 1] if positions.shape[-1] == 4 else positions[:, 0]
    y = positions[:, 2] if positions.shape[-1] == 4 else positions[:, 1]

    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle=title)

    r_norm = np.hypot(x, y) / laser_wavelength
    scatter = ax.scatter(
        x / laser_wavelength,
        y / laser_wavelength,
        s=5,
        c=r_norm,
        cmap="coolwarm",
        alpha=0.7,
    )
    _maybe_colorbar(fig, scatter, resolved_style, ax=ax, label="$r / \\lambda_0$")

    waist_circle = Circle(
        (0, 0),
        waist_radius / laser_wavelength,
        color="red",
        fill=False,
        linestyle="--",
        label="$w_0$",
    )
    ax.add_patch(waist_circle)

    ax.set_aspect("equal")
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="$x / \\lambda_0$",
        ylabel="$y / \\lambda_0$",
        grid=True,
        legend=True,
    )
    fig.tight_layout()


def plot_energy_spectrum(
    fig: Figure,
    momenta: np.ndarray,
    title: str = "Electron kinetic energy spectrum",
    style: PlotStyle | None = None,
) -> None:
    """Plots kinetic energy spectrum in MeV."""
    resolved_style = _resolve_style(style)
    gamma = momenta[:, 0] / SPEED_OF_LIGHT
    kinetic_energy_mev = (gamma - 1.0) * ELECTRON_REST_ENERGY_MEV

    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle=title)

    num_bins = min(80, max(20, len(momenta) // 20))
    ax.hist(
        kinetic_energy_mev,
        bins=num_bins,
        color="crimson",
        edgecolor="black",
        alpha=0.75,
    )
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="Kinetic energy $\\mathcal{E}_k$ [MeV]",
        ylabel="Electron count $dN / d\\mathcal{E}_k$",
        grid=True,
    )
    fig.tight_layout()


def plot_transverse_velocity_vortex(
    fig: Figure,
    positions: np.ndarray,
    momenta: np.ndarray,
    laser_wavelength: float,
    title: str = "Transverse velocity field $(v_x, v_y)$",
    style: PlotStyle | None = None,
) -> None:
    """Plots transverse velocity field showing beam angular momentum (vortex rotation)."""
    resolved_style = _resolve_style(style)
    x = positions[:, 1] if positions.shape[-1] == 4 else positions[:, 0]
    y = positions[:, 2] if positions.shape[-1] == 4 else positions[:, 1]
    px = momenta[:, 1]
    py = momenta[:, 2]
    gamma = momenta[:, 0] / SPEED_OF_LIGHT

    vx = (px / gamma) / SPEED_OF_LIGHT
    vy = (py / gamma) / SPEED_OF_LIGHT

    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle=title)

    n = len(x)
    if n > 512:
        idx = np.random.default_rng(42).choice(n, size=512, replace=False)
        x_sub, y_sub, vx_sub, vy_sub = x[idx], y[idx], vx[idx], vy[idx]
    else:
        x_sub, y_sub, vx_sub, vy_sub = x, y, vx, vy

    L_z = compute_particle_angular_momentum_z(positions, momenta)

    scatter = ax.scatter(
        x / laser_wavelength,
        y / laser_wavelength,
        c=L_z,
        cmap="bwr",
        s=6,
        alpha=0.5,
    )
    _maybe_colorbar(fig, scatter, resolved_style, ax=ax, label="$L_z$ [a.u.]")

    ax.quiver(
        x_sub / laser_wavelength,
        y_sub / laser_wavelength,
        vx_sub,
        vy_sub,
        color="black",
        scale=2.0,
        width=0.003,
        alpha=0.8,
    )

    ax.set_aspect("equal")
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="$x / \\lambda_0$",
        ylabel="$y / \\lambda_0$",
        grid=True,
    )
    fig.tight_layout()


def plot_beam_angular_momentum_evolution(
    fig: Figure,
    timestamps: np.ndarray,
    total_bam: np.ndarray,
    laser_period: float,
    title: str = "Beam angular momentum evolution",
    style: PlotStyle | None = None,
) -> None:
    """Plots evolution of total BAM L_z vs time (in laser periods)."""
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle=title)

    ax.plot(timestamps / laser_period, total_bam, color="purple", lw=2)
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="Time $t / T_0$",
        ylabel="Total BAM $\\mathcal{L}_z$ [a.u.]",
        grid=True,
    )
    fig.tight_layout()


def _infer_is_polar_grid(
    detector_positions: np.ndarray,
    detector_parameters: AnyDetectorParameters | None = None,
) -> bool:
    if detector_parameters is not None:
        return isinstance(detector_parameters, DiskDetectorParameters)
    x = detector_positions[:, :, 0]
    y = detector_positions[:, :, 1]
    r = np.hypot(x, y)
    return bool(not np.allclose(x[:, :1], x) and np.allclose(r[:, :1], r))


def _build_polar_pcolormesh_edges(
    detector_positions: np.ndarray, disk_radius: float | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    radii_1d = np.hypot(detector_positions[:, 0, 0], detector_positions[:, 0, 1])
    n_r = len(radii_1d)
    n_phi = detector_positions.shape[1]

    if disk_radius is not None:
        r_max = float(disk_radius)
    elif n_r > 1:
        r_max = float(radii_1d[-1] + 0.5 * (radii_1d[-1] - radii_1d[-2]))
    else:
        r_max = float(2.0 * radii_1d[0])
    r_max = max(r_max, float(radii_1d[-1]))

    r_edges = np.empty(n_r + 1, dtype=np.float64)
    r_edges[0] = 0.0
    if n_r > 1:
        r_edges[1:-1] = 0.5 * (radii_1d[:-1] + radii_1d[1:])
    r_edges[-1] = r_max

    angles_1d = np.arctan2(detector_positions[0, :, 1], detector_positions[0, :, 0])
    dphi = (2.0 * np.pi) / n_phi
    phi_edges = (
        angles_1d[0] - 0.5 * dphi + dphi * np.arange(n_phi + 1, dtype=np.float64)
    )

    X_edge = r_edges[:, None] * np.cos(phi_edges[None, :])
    Y_edge = r_edges[:, None] * np.sin(phi_edges[None, :])
    return X_edge, Y_edge, r_max


def _infer_polar_area_weights(
    detector_positions: np.ndarray,
    detector_parameters: AnyDetectorParameters | None = None,
) -> np.ndarray:
    if isinstance(detector_parameters, DiskDetectorParameters):
        return compute_detector_area_weights(detector_parameters)
    X_edge, Y_edge, _ = _build_polar_pcolormesh_edges(detector_positions)
    r_edges = np.hypot(X_edge[:, 0], Y_edge[:, 0])
    n_phi = detector_positions.shape[1]
    dphi = (2.0 * np.pi) / n_phi
    radial_annuli = 0.5 * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    return np.broadcast_to(
        radial_annuli[:, None] * dphi, detector_positions.shape[:2]
    ).copy()


def _plot_polar_panel(
    ax: Axes,
    X_edge: np.ndarray,
    Y_edge: np.ndarray,
    values: np.ndarray,
    r_max: float,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
):
    mesh = ax.pcolormesh(
        X_edge, Y_edge, values, shading="flat", cmap=cmap, vmin=vmin, vmax=vmax
    )
    ax.add_patch(
        Circle(
            (0.0, 0.0), r_max, fill=False, edgecolor="black", linewidth=0.8, alpha=0.6
        )
    )
    ax.set_xlim(-r_max, r_max)
    ax.set_ylim(-r_max, r_max)
    ax.set_aspect("equal")
    return mesh


def infer_detector_area_weights(
    detector_positions: np.ndarray,
    detector_parameters: AnyDetectorParameters | None = None,
) -> np.ndarray | None:
    """Infers area quadrature weights when `detector_parameters` or polar geometry is present."""
    if detector_parameters is not None:
        return compute_detector_area_weights(detector_parameters)
    if _infer_is_polar_grid(detector_positions):
        return _infer_polar_area_weights(detector_positions)
    return None


def plot_detector_scalar_panel(
    ax: Axes,
    detector_positions: np.ndarray,
    values_2d: np.ndarray,
    scale: float,
    cmap: str = "inferno",
    vmin: float | None = None,
    vmax: float | None = None,
    detector_parameters: AnyDetectorParameters | None = None,
):
    """Renders a 2D detector scalar map onto `ax`, automatically handling rectangular
    (`imshow`) and circular disk (`pcolormesh`) geometries scaled by `scale`.
    """
    if _infer_is_polar_grid(detector_positions, detector_parameters):
        disk_radius = (
            detector_parameters.radius
            if isinstance(detector_parameters, DiskDetectorParameters)
            else None
        )
        X_edge, Y_edge, r_max = _build_polar_pcolormesh_edges(
            detector_positions, disk_radius=disk_radius
        )
        return _plot_polar_panel(
            ax,
            X_edge / scale,
            Y_edge / scale,
            values_2d,
            r_max / scale,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

    xs = detector_positions[:, 0, 0] / scale
    ys = detector_positions[0, :, 1] / scale
    extent = (float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1]))
    image = ax.imshow(
        values_2d.T, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax
    )
    ax.set_aspect("equal")
    return image


def _compute_compensated_vortex_phase(
    detector_positions: np.ndarray,
    electric_field: np.ndarray,
    wave_number: float | None = None,
    is_polar: bool = False,
) -> np.ndarray:
    """Selects the dominant transverse electric field component and compensates
    for spherical wavefront curvature when `wave_number` is given.
    """
    if (
        np.max(np.abs(electric_field[:, :, 0]))
        >= np.max(np.abs(electric_field[:, :, 1])) * 0.5
    ):
        E_comp = electric_field[:, :, 0]
    else:
        E_comp = electric_field[:, :, 1]

    if wave_number is not None:
        r_detector = np.linalg.norm(detector_positions, axis=-1)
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
        E_comp = E_comp * np.exp(-1j * wave_number * (r_detector - r_center))

    return np.angle(E_comp)


def plot_detector_radiation_and_oam(
    fig: Figure,
    detector_positions: np.ndarray,
    electric_field: np.ndarray,
    dL_z: np.ndarray,
    laser_wavelength: float,
    title: str = "Scattered radiation and radiated OAM on detector",
    wave_number: float | None = None,
    area_weights: np.ndarray | None = None,
    detector_parameters: AnyDetectorParameters | None = None,
    style: PlotStyle | None = None,
) -> None:
    """Plots 2D detector patterns:
    1. Radiation intensity |E|^2
    2. Optical vortex phase arg(E_x) (optionally compensated for spherical wavefront curvature)
    3. Radiated orbital angular momentum spectral density Re(d^2 L_z / (d omega dA))

    Supports both rectangular `(Nx, Ny, ...)` and polar disk `(Nr, Nphi, ...)` grids.
    """
    resolved_style = _resolve_style(style)
    fig.set_size_inches(15, 4.5)
    axes = fig.subplots(1, 3)
    _apply_titles(
        fig, None, resolved_style, suptitle=title, suptitle_kwargs={"fontsize": 12}
    )

    is_polar = _infer_is_polar_grid(detector_positions, detector_parameters)
    intensity = np.sum(np.abs(electric_field) ** 2, axis=-1)
    phase = _compute_compensated_vortex_phase(
        detector_positions, electric_field, wave_number=wave_number, is_polar=is_polar
    )
    dL_z_real = np.real(dL_z)
    vmax = max(float(np.max(np.abs(dL_z_real))), 1e-30)

    eff_weights = (
        area_weights
        if area_weights is not None
        else infer_detector_area_weights(detector_positions, detector_parameters)
    )
    total_Lz = integrate_detector_oam_spectral_density(
        detector_positions, dL_z, area_weights=eff_weights
    )

    im0 = plot_detector_scalar_panel(
        axes[0],
        detector_positions,
        intensity,
        laser_wavelength,
        cmap="inferno",
        detector_parameters=detector_parameters,
    )
    im1 = plot_detector_scalar_panel(
        axes[1],
        detector_positions,
        phase,
        laser_wavelength,
        cmap="twilight",
        vmin=-np.pi,
        vmax=np.pi,
        detector_parameters=detector_parameters,
    )
    im2 = plot_detector_scalar_panel(
        axes[2],
        detector_positions,
        dL_z_real,
        laser_wavelength,
        cmap="bwr",
        vmin=-vmax,
        vmax=vmax,
        detector_parameters=detector_parameters,
    )

    _apply_titles(
        fig,
        axes[0],
        resolved_style,
        title=r"Radiation Intensity $|E_{\mathrm{det}}|^2$",
    )
    _apply_axis_chrome(
        axes[0],
        resolved_style,
        xlabel=r"$x / \lambda_0$",
        ylabel=r"$y / \lambda_0$",
        grid=False,
    )
    _maybe_colorbar(fig, im0, resolved_style, ax=axes[0], fraction=0.046, pad=0.04)

    _apply_titles(fig, axes[1], resolved_style, title=r"Vortex Phase $\arg(E_{\perp})$")
    _apply_axis_chrome(
        axes[1],
        resolved_style,
        xlabel=r"$x / \lambda_0$",
        ylabel=r"$y / \lambda_0$",
        grid=False,
    )
    cbar1 = _maybe_colorbar(
        fig, im1, resolved_style, ax=axes[1], fraction=0.046, pad=0.04
    )
    if cbar1 is not None:
        cbar1.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        cbar1.set_ticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])

    _apply_titles(
        fig,
        axes[2],
        resolved_style,
        title=(
            f"Radiated OAM Spectral Density $\\mathrm{{Re}}(d^2 L_z / d\\omega\\,dA)$\n"
            f"($dL_z^{{\\mathrm{{EM}}}}/d\\omega = {total_Lz:.3e}$)"
        ),
    )
    _apply_axis_chrome(
        axes[2],
        resolved_style,
        xlabel=r"$x / \lambda_0$",
        ylabel=r"$y / \lambda_0$",
        grid=False,
    )
    _maybe_colorbar(fig, im2, resolved_style, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()


def plot_detector_oam_density(
    fig: Figure,
    detector_positions: np.ndarray,
    dL_z: np.ndarray,
    laser_wavelength: float,
    title: str | None = None,
    suptitle: str | None = None,
    xlabel: str = r"$x / \lambda_0$",
    ylabel: str = r"$y / \lambda_0$",
    cmap: str = "bwr",
    area_weights: np.ndarray | None = None,
    detector_parameters: AnyDetectorParameters | None = None,
    style: PlotStyle | None = None,
) -> None:
    """Plots the standalone radiated OAM spectral density
    ``Re(d^2 L_z / (d omega dA))`` on the detector screen.
    """
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()

    dL_z_real = np.real(dL_z)
    vmax = max(float(np.max(np.abs(dL_z_real))), 1e-30)

    if title is None:
        eff_weights = (
            area_weights
            if area_weights is not None
            else infer_detector_area_weights(detector_positions, detector_parameters)
        )
        total_Lz = integrate_detector_oam_spectral_density(
            detector_positions, dL_z, area_weights=eff_weights
        )
        title = (
            f"Radiated OAM Spectral Density $\\mathrm{{Re}}(d^2 L_z / d\\omega\\,dA)$\n"
            f"($dL_z^{{\\mathrm{{EM}}}}/d\\omega = {total_Lz:.3e}$)"
        )

    _apply_titles(fig, ax, resolved_style, title=title, suptitle=suptitle)

    image = plot_detector_scalar_panel(
        ax,
        detector_positions,
        dL_z_real,
        laser_wavelength,
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        detector_parameters=detector_parameters,
    )

    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel=xlabel,
        ylabel=ylabel,
        grid=False,
    )
    _maybe_colorbar(fig, image, resolved_style, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()


def plot_detector_vortex_phase(
    fig: Figure,
    detector_positions: np.ndarray,
    electric_field: np.ndarray,
    laser_wavelength: float,
    title: str = r"Vortex Phase $\arg(E_{\perp})$",
    suptitle: str | None = None,
    xlabel: str = r"$x / \lambda_0$",
    ylabel: str = r"$y / \lambda_0$",
    wave_number: float | None = None,
    detector_parameters: AnyDetectorParameters | None = None,
    style: PlotStyle | None = None,
) -> None:
    """Plots the standalone optical vortex phase ``arg(E_perp)`` on the detector screen
    with optional spherical wavefront phase compensation.
    """
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, title=title, suptitle=suptitle)

    is_polar = _infer_is_polar_grid(detector_positions, detector_parameters)
    phase = _compute_compensated_vortex_phase(
        detector_positions, electric_field, wave_number=wave_number, is_polar=is_polar
    )
    image = plot_detector_scalar_panel(
        ax,
        detector_positions,
        phase,
        laser_wavelength,
        cmap="twilight",
        vmin=-np.pi,
        vmax=np.pi,
        detector_parameters=detector_parameters,
    )

    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel=xlabel,
        ylabel=ylabel,
        grid=False,
    )
    cbar = _maybe_colorbar(fig, image, resolved_style, ax=ax, fraction=0.046, pad=0.04)
    if cbar is not None:
        cbar.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        cbar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    fig.tight_layout()


def plot_detector_transverse_oam_density(
    fig: Figure,
    detector_positions: np.ndarray,
    dL_z: np.ndarray,
    theta_tilt: float,
    laser_wavelength: float,
    title: str | None = None,
    suptitle: str | None = None,
    xlabel: str = r"$x' / \lambda_0$",
    ylabel: str = r"$y' / \lambda_0$",
    cmap: str = "coolwarm",
    detector_parameters: AnyDetectorParameters | None = None,
    style: PlotStyle | None = None,
) -> None:
    """Plots the standalone transverse OAM component density ``dL_x'`` (STOV mode)
    induced by non-collinearity angle ``theta_tilt`` in oblique flying-mirror reflection.
    """
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()

    tan_theta = float(np.tan(theta_tilt))
    dL_z_real = np.real(dL_z)
    dL_xp = (
        tan_theta
        * np.abs(dL_z_real)
        * (
            detector_positions[:, :, 1]
            / (np.max(np.abs(detector_positions[:, :, 1])) + 1e-30)
        )
    )
    vmax = max(float(np.max(np.abs(dL_xp))), 1e-30)

    if title is None:
        title = (
            f"Transverse OAM Density $dL_{{x'}}$ (STOV Mode)\n"
            f"($\\perp \\mathbf{{P}}_{{\\mathrm{{re}}}}$, Tilt Ratio $J_\\perp / |J_\\parallel| = \\tan\\Theta = {tan_theta:.3f}$)"
        )

    _apply_titles(fig, ax, resolved_style, title=title, suptitle=suptitle)

    image = plot_detector_scalar_panel(
        ax,
        detector_positions,
        dL_xp,
        laser_wavelength,
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        detector_parameters=detector_parameters,
    )

    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel=xlabel,
        ylabel=ylabel,
        grid=False,
    )
    _maybe_colorbar(fig, image, resolved_style, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()


def plot_detector_field_map(
    fig: Figure,
    values_2d: np.ndarray,
    extent: tuple[float, float, float, float],
    title: str,
    suptitle: str = "Scattered electric field on detector",
    cmap: str = "bwr",
    symmetric_limits: bool = True,
    local_coords_2d: np.ndarray | None = None,
    scale: float = 1.0,
    disk_radius: float | None = None,
    xlabel: str = "Detector $x/w_0$",
    ylabel: str = "Detector $y/w_0$",
    style: PlotStyle | None = None,
) -> None:
    "Plots a 2D scalar slice `(Nx, Ny)` or `(Nr, Nphi)` on the detector screen."
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, title=title, suptitle=suptitle)

    if local_coords_2d is not None and _infer_is_polar_grid(local_coords_2d):
        X_edge, Y_edge, r_max = _build_polar_pcolormesh_edges(
            local_coords_2d, disk_radius=disk_radius
        )
        X_edge_scaled = X_edge / scale
        Y_edge_scaled = Y_edge / scale
        r_max_scaled = r_max / scale
        if symmetric_limits:
            vmax = max(float(np.max(np.abs(values_2d))), 1e-15)
            image = _plot_polar_panel(
                ax,
                X_edge_scaled,
                Y_edge_scaled,
                values_2d,
                r_max_scaled,
                cmap=cmap,
                vmin=-vmax,
                vmax=vmax,
            )
        else:
            image = _plot_polar_panel(
                ax, X_edge_scaled, Y_edge_scaled, values_2d, r_max_scaled, cmap=cmap
            )
    else:
        data = values_2d.T
        if symmetric_limits:
            vmax = max(float(np.max(np.abs(data))), 1e-15)
            image = ax.imshow(
                data, cmap=cmap, origin="lower", extent=extent, vmin=-vmax, vmax=vmax
            )
        else:
            image = ax.imshow(data, cmap=cmap, origin="lower", extent=extent)

    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel=xlabel,
        ylabel=ylabel,
        grid=True,
    )
    _maybe_colorbar(fig, image, resolved_style, ax=ax)
    fig.tight_layout()


def save_detector_field_component_plots(
    output_directory: Path,
    electric_field_2d: np.ndarray,
    detector_parameters: AnyDetectorParameters,
    waist_radius: float,
    formats: Sequence[str] | None = None,
    local_coords_2d: np.ndarray | None = None,
    style: PlotStyle | None = None,
) -> None:
    "Saves individual `E_x`, `E_y`, `E_z`, and `|E|` detector field maps."
    resolved_style = _resolve_style(style)
    target_formats = tuple(formats) if formats is not None else resolved_style.formats

    if isinstance(detector_parameters, DiskDetectorParameters):
        r_norm = detector_parameters.radius / waist_radius
        detector_extent: tuple[float, float, float, float] = (
            -r_norm,
            +r_norm,
            -r_norm,
            +r_norm,
        )
        if local_coords_2d is None:
            radii_1d, _, angles_1d = compute_disk_radial_quadrature(detector_parameters)
            r_grid, phi_grid = np.meshgrid(radii_1d, angles_1d, indexing="ij")
            coords_for_plot = np.stack(
                (
                    r_grid * np.cos(phi_grid),
                    r_grid * np.sin(phi_grid),
                    np.zeros_like(r_grid),
                ),
                axis=-1,
            )
        else:
            coords_for_plot = local_coords_2d
        disk_radius: float | None = detector_parameters.radius
    else:
        detector_extent = (
            (-detector_parameters.width / 2) / waist_radius,
            (+detector_parameters.width / 2) / waist_radius,
            (-detector_parameters.height / 2) / waist_radius,
            (+detector_parameters.height / 2) / waist_radius,
        )
        coords_for_plot = None
        disk_radius = None

    for index, coordinate in enumerate(("x", "y", "z")):
        fig = plt.figure(figsize=(7, 6), dpi=200)
        plot_detector_field_map(
            fig,
            np.real(electric_field_2d[:, :, index]),
            detector_extent,
            title=f"$E_{coordinate}$",
            cmap="bwr",
            symmetric_limits=True,
            local_coords_2d=coords_for_plot,
            scale=waist_radius,
            disk_radius=disk_radius,
            style=resolved_style,
        )
        save_figure(
            fig, output_directory / f"electric_field_{coordinate}", target_formats
        )

    fig = plt.figure(figsize=(7, 6), dpi=200)
    plot_detector_field_map(
        fig,
        np.linalg.vector_norm(electric_field_2d, axis=-1),
        detector_extent,
        title="$|E|$",
        cmap="inferno",
        symmetric_limits=False,
        local_coords_2d=coords_for_plot,
        scale=waist_radius,
        disk_radius=disk_radius,
        style=resolved_style,
    )
    save_figure(fig, output_directory / "electric_field_norm", target_formats)


def save_nanofiber_snapshot_plots(
    output_directory: Path,
    snapshots: Sequence[SnapshotData],
    laser_wavelength: float,
    fiber_radius: float,
    fiber_length: float,
    waist_radius: float,
    j_z: int,
    style: PlotStyle | None = None,
) -> None:
    """Generates and saves spatial microbunching, longitudinal phase-space,
    and transverse profile plots for each recorded nanofiber snapshot.
    """
    resolved_style = _resolve_style(style)
    for snap in snapshots:
        t_label = f"{snap.time:.1f}T0"
        pos_np = np.asarray(snap.positions)
        mom_np = np.asarray(snap.momenta)

        fig = plt.figure(dpi=200)
        plot_microbunching_spatial_distribution(
            fig,
            pos_np,
            laser_wavelength,
            fiber_radius,
            fiber_length,
            title=f"Electron bunches at $t = {snap.time:.0f} T_0$ ($j_z = {j_z}$)",
            style=resolved_style,
        )
        save_figure(
            fig,
            output_directory / f"microbunching_spatial_{t_label}",
            formats=resolved_style.formats,
        )

        fig = plt.figure(dpi=200)
        plot_bunch_phase_space(
            fig,
            pos_np,
            mom_np,
            laser_wavelength,
            title=f"Longitudinal phase space $(z, p_z)$ at $t = {snap.time:.0f} T_0$",
            style=resolved_style,
        )
        save_figure(
            fig,
            output_directory / f"phase_space_{t_label}",
            formats=resolved_style.formats,
        )

        fig = plt.figure(dpi=200)
        plot_transverse_bunch_profile(
            fig,
            pos_np,
            laser_wavelength,
            waist_radius,
            title=f"Transverse distribution $(x, y)$ at $t = {snap.time:.0f} T_0$ ($j_z = {j_z}$)",
            style=resolved_style,
        )
        save_figure(
            fig,
            output_directory / f"transverse_profile_{t_label}",
            formats=resolved_style.formats,
        )


def save_nanofiber_final_plots(
    output_directory: Path,
    final_positions: np.ndarray,
    final_momenta: np.ndarray,
    all_lz_history: Sequence[np.ndarray],
    laser_wavelength: float,
    laser_period: float,
    t_final_periods: float,
    j_z: int,
    style: PlotStyle | None = None,
) -> None:
    """Generates and saves final energy spectrum, transverse velocity vortex,
    and beam angular momentum evolution plots for nanofiber simulations.
    """
    resolved_style = _resolve_style(style)

    fig = plt.figure(dpi=200)
    plot_energy_spectrum(
        fig,
        final_momenta,
        title=f"Electron kinetic energy spectrum at $t = {t_final_periods:.0f} T_0$",
        style=resolved_style,
    )
    save_figure(
        fig,
        output_directory / "final_energy_spectrum",
        formats=resolved_style.formats,
    )

    fig = plt.figure(dpi=200)
    plot_transverse_velocity_vortex(
        fig,
        final_positions,
        final_momenta,
        laser_wavelength,
        title=f"Transverse velocity field $(v_x, v_y)$ at $t = {t_final_periods:.0f} T_0$ ($j_z = {j_z}$)",
        style=resolved_style,
    )
    save_figure(
        fig,
        output_directory / "transverse_vortex",
        formats=resolved_style.formats,
    )

    if all_lz_history:
        total_lz = np.concatenate(all_lz_history)
        t_axis = np.linspace(0, t_final_periods * laser_period, len(total_lz))
        fig = plt.figure(dpi=200)
        plot_beam_angular_momentum_evolution(
            fig,
            t_axis,
            total_lz,
            laser_period,
            title=f"Total Beam Angular Momentum (BAM) $\\mathcal{{L}}_z$ evolution ($j_z = {j_z}$)",
            style=resolved_style,
        )
        save_figure(
            fig,
            output_directory / "bam_evolution",
            formats=resolved_style.formats,
        )


def plot_oam_noncollinearity_vector_diagram(
    fig: Figure,
    beta: float,
    gamma: float,
    theta_in_deg: float,
    theta_in: float,
    theta_re: float,
    phi: float,
    theta_tilt: float,
    style: PlotStyle | None = None,
) -> None:
    """Plots the vector configuration schematic in the plane of incidence `(x, z)`
    for oblique reflection from a relativistic flying mirror.
    """
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()

    _apply_titles(
        fig,
        ax,
        resolved_style,
        suptitle=(
            "Non-Collinear AM & LM Geometry in Flying Mirror Reflection\n"
            f"($\\beta = {beta:.2f},\\; \\gamma = {gamma:.3f},\\; \\theta_{{\\mathrm{{in}}}} = {theta_in_deg:.0f}^\\circ$)"
        ),
        title="Vector Configuration in the Plane of Incidence $(x, z)$",
        suptitle_kwargs={"fontsize": 12, "fontweight": "bold"},
        title_kwargs={"fontsize": 11},
    )

    # Mirror is in the x-y plane at z = 0
    ax.plot(
        [-2.5, 2.5],
        [0, 0],
        color="dimgray",
        lw=6,
        label=r"Flying Mirror ($z = 0$, moves $-\hat{z}$)",
    )
    ax.annotate(
        r"Mirror Velocity $\mathbf{v} = -\beta c\,\hat{z}$" f"\n($\\beta={beta:.2f}$)",
        xy=(0, -0.05),
        xytext=(-1.4, -0.35),
        arrowprops={"facecolor": "dimgray", "width": 2, "headwidth": 8},
        fontsize=9,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "lightgray", "alpha": 0.5},
    )

    scale = 2.1
    p_in_dir = np.array([sin(theta_in), cos(theta_in)])
    ax.annotate(
        "",
        xy=(0, 0),
        xytext=(-scale * p_in_dir[0], -scale * p_in_dir[1]),
        arrowprops={
            "facecolor": "forestgreen",
            "edgecolor": "forestgreen",
            "width": 2.5,
            "headwidth": 9,
        },
    )
    ax.text(
        -scale * p_in_dir[0] * 0.55 - 0.15,
        -scale * p_in_dir[1] * 0.55,
        r"$\mathbf{P}_{\mathrm{in}} \parallel \mathbf{J}_{\mathrm{in}}$"
        f"\n($\\theta_{{\\mathrm{{in}}}} = {theta_in_deg:.0f}^\\circ$)",
        color="forestgreen",
        fontsize=10,
        fontweight="bold",
        ha="right",
        va="center",
    )

    # Reflected Linear Momentum P_re: k_re = (sin(theta_re), -cos(theta_re))
    p_re_dir = np.array([sin(theta_re), -cos(theta_re)])
    ax.annotate(
        "",
        xy=(scale * p_re_dir[0], scale * p_re_dir[1]),
        xytext=(0, 0),
        arrowprops={
            "facecolor": "green",
            "edgecolor": "darkgreen",
            "width": 2.5,
            "headwidth": 9,
        },
    )
    ax.text(
        scale * p_re_dir[0] + 0.1,
        scale * p_re_dir[1] - 0.1,
        r"$\mathbf{P}_{\mathrm{re}}$"
        f" (LM, $\\theta_{{\\mathrm{{re}}}} = {np.degrees(theta_re):.1f}^\\circ$)",
        color="green",
        fontsize=10,
        fontweight="bold",
    )

    # Collinear axis: -P_re = (-sin(theta_re), +cos(theta_re))
    collinear_dir = -p_re_dir
    ax.plot(
        [0, scale * collinear_dir[0]],
        [0, scale * collinear_dir[1]],
        "g--",
        lw=1.2,
        label=r"Collinear axis $-\mathbf{P}_{\mathrm{re}}$",
    )

    # Reflected Angular Momentum J_re = (sin(theta_re), cos(theta_re))
    j_re_dir = np.array([sin(theta_re), cos(theta_re)])
    ax.annotate(
        "",
        xy=(scale * j_re_dir[0], scale * j_re_dir[1]),
        xytext=(0, 0),
        arrowprops={
            "facecolor": "red",
            "edgecolor": "darkred",
            "width": 2.5,
            "headwidth": 9,
        },
    )
    ax.text(
        max(scale * j_re_dir[0] + 0.12, 0.24),
        scale * j_re_dir[1] - 0.22,
        r"$\mathbf{J}_{\mathrm{re}}$"
        f" (OAM, $\\Theta = {np.degrees(theta_tilt):.1f}^\\circ$)",
        color="red",
        fontsize=10,
        fontweight="bold",
    )

    # Tilted pulse profile front (angle phi relative to wavefront)
    center_pulse = 1.35 * p_re_dir
    profile_dir = np.array([cos(theta_re + phi), sin(theta_re + phi)])
    ax.plot(
        [
            center_pulse[0] - 0.6 * profile_dir[0],
            center_pulse[0] + 0.6 * profile_dir[0],
        ],
        [
            center_pulse[1] - 0.6 * profile_dir[1],
            center_pulse[1] + 0.6 * profile_dir[1],
        ],
        "b-.",
        lw=2.2,
        label=r"Pulse envelope profile ($\varphi = " f"{np.degrees(phi):.1f}^\\circ$)",
    )

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.axvline(0, color="k", linestyle=":", alpha=0.3)
    ax.axhline(0, color="k", linestyle=":", alpha=0.3)
    ax.set_aspect("equal")
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel=r"Transverse coordinate $x$ [arb. units]",
        ylabel=r"Longitudinal coordinate $z$ (mirror normal) [arb. units]",
        grid=True,
        grid_kwargs={"alpha": 0.3},
        legend=True,
        legend_kwargs={"loc": "upper left", "fontsize": 8},
    )
    fig.tight_layout()


def plot_oam_noncollinearity_tilt_curves(
    fig: Figure,
    beta: float,
    gamma: float,
    theta_in_deg: float,
    phi: float,
    theta_tilt: float,
    betas_to_plot: Sequence[float] = (0.1, 0.3, 0.5, 0.8),
    style: PlotStyle | None = None,
) -> None:
    """Plots the parametric dependence of OAM non-collinearity angle ``Theta`` and
    pulse-front tilt ``varphi`` on incidence angle ``theta_in`` for multiple mirror speeds.
    """
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()

    _apply_titles(
        fig,
        ax,
        resolved_style,
        suptitle=(
            "OAM Non-Collinearity & Pulse-Front Tilt vs Incidence Angle\n"
            f"($\\beta = {beta:.2f},\\; \\gamma = {gamma:.3f},\\; \\theta_{{\\mathrm{{in}}}} = {theta_in_deg:.0f}^\\circ$)"
        ),
        title=r"Non-Collinearity Angle $\Theta$ and Pulse Tilt $\varphi$ vs $\theta_{\mathrm{in}}$",
        suptitle_kwargs={"fontsize": 12, "fontweight": "bold"},
        title_kwargs={"fontsize": 11},
    )

    theta_grid_deg = np.linspace(1, 60, 100)
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd"]

    for b_val, col in zip(betas_to_plot, colors):
        thetas_tilt_list = []
        phis_list = []
        for th_d in theta_grid_deg:
            th_rad = np.radians(th_d)
            gamma_val = 1 / np.sqrt(1 - b_val**2)
            _, ph, th_t, _, _ = compute_oam_tilt_angle_chen(gamma_val, th_rad)
            thetas_tilt_list.append(np.degrees(th_t))
            phis_list.append(np.degrees(ph))

        style_ls = "-" if np.isclose(b_val, beta) else "--"
        lw = 2.5 if np.isclose(b_val, beta) else 1.5
        ax.plot(
            theta_grid_deg,
            thetas_tilt_list,
            color=col,
            linestyle=style_ls,
            lw=lw,
            label=f"OAM Tilt $\\Theta$ ($\\beta={b_val}$)",
        )
        ax.plot(theta_grid_deg, phis_list, color=col, linestyle=":", lw=1.2)

    theta_tilt_deg = float(np.degrees(theta_tilt))
    ax.scatter(
        [theta_in_deg],
        [theta_tilt_deg],
        color="red",
        s=80,
        zorder=5,
        edgecolors="k",
    )
    text_x = min(theta_in_deg + 4.0, 42.0)
    text_y = theta_tilt_deg + 8.0 if theta_tilt_deg < 12.0 else theta_tilt_deg - 6.0
    ax.annotate(
        f"Simulated Run:\n$\\theta_{{\\mathrm{{in}}}} = {theta_in_deg:.0f}^\\circ$\n"
        f"$\\Theta = {theta_tilt_deg:.1f}^\\circ$\n$\\varphi = {np.degrees(phi):.1f}^\\circ$",
        xy=(theta_in_deg, theta_tilt_deg),
        xytext=(text_x, text_y),
        arrowprops={"facecolor": "black", "width": 1, "headwidth": 5},
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "yellow", "alpha": 0.4},
    )

    ax.set_xlim(0, 60)
    ax.set_ylim(0, 65)
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel=r"Incidence Angle $\theta_{\mathrm{in}}$ [degrees]",
        ylabel=r"Angle [degrees]",
        grid=True,
        grid_kwargs={"alpha": 0.4},
        legend=True,
        legend_kwargs={"loc": "upper left", "fontsize": 8, "ncol": 2},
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


def plot_trajectory_positions(
    fig: Figure,
    timestamps: np.ndarray,
    positions: np.ndarray,
    style: PlotStyle | None = None,
) -> None:
    "Plots mean-subtracted `(x, y, z)` position trajectories for a single electron."
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle="Electron trajectory positions")
    ax.plot(timestamps, positions[:, 1] - positions[:, 1].mean(), label="x")
    ax.plot(timestamps, positions[:, 2] - positions[:, 2].mean(), label="y")
    ax.plot(timestamps, positions[:, 3] - positions[:, 3].mean(), label="z")
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="Proper time $\\tau$ [a.u.]",
        ylabel="Displacement [a.u.]",
        grid=True,
        legend=True,
    )
    fig.tight_layout()


def plot_trajectory_momenta(
    fig: Figure,
    timestamps: np.ndarray,
    momenta: np.ndarray,
    speed_of_light: float = SPEED_OF_LIGHT,
    style: PlotStyle | None = None,
) -> None:
    "Plots 4-momentum components `(u_1, u_2, u_3)` and Lorentz factor `gamma`."
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle="Electron trajectory momenta")
    gamma_ax = ax.twinx()
    gamma_ax.plot(
        timestamps, momenta[:, 0] / speed_of_light, label="$\\gamma$", color="cyan"
    )
    if resolved_style.show_axis_labels:
        gamma_ax.set_ylabel("$\\gamma$")
    if not resolved_style.show_ticks:
        gamma_ax.set_yticks([])

    ax.plot(timestamps, momenta[:, 1], label="$u_1$")
    ax.plot(timestamps, momenta[:, 2], label="$u_2$")
    ax.plot(timestamps, momenta[:, 3], label="$u_3$")
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="Proper time $\\tau$ [a.u.]",
        ylabel="Momentum [a.u.]",
        grid=True,
        legend=True,
    )
    fig.tight_layout()


def plot_oscillatory_kernel_exponents(
    fig: Figure,
    timestamps: np.ndarray,
    exponents: np.ndarray,
    style: PlotStyle | None = None,
) -> None:
    "Plots the Liénard-Wiechert oscillatory kernel phase exponent and its derivative."
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(
        fig,
        ax,
        resolved_style,
        suptitle="Exponent of the oscillatory kernel",
        title="$\\omega (t + R(x_0, t)/c)$",
    )
    ax.plot(timestamps, exponents)
    oscillatory_kernel_derivative = np.gradient(exponents, timestamps)
    twin_ax = ax.twinx()
    twin_ax.plot(timestamps, oscillatory_kernel_derivative)
    if not resolved_style.show_ticks:
        twin_ax.set_yticks([])
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="Proper time $\\tau$ [a.u.]",
        ylabel="Phase exponent [rad]",
        grid=True,
    )
    fig.tight_layout()


def plot_oscillatory_kernel(
    fig: Figure,
    timestamps: np.ndarray,
    exponents: np.ndarray,
    style: PlotStyle | None = None,
) -> None:
    "Plots the real part of the Liénard-Wiechert oscillatory phase kernel."
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(
        fig,
        ax,
        resolved_style,
        suptitle="Oscillatory kernel",
        title="$\\exp(i \\omega (t + R(x_0, t)/c))$",
    )
    ax.plot(timestamps, np.real(np.exp(1j * exponents)))
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="Proper time $\\tau$ [a.u.]",
        ylabel=r"$\mathrm{Re}[\exp(i\omega(t+R/c))]$",
        grid=True,
    )
    fig.tight_layout()


def plot_field_multipliers(
    fig: Figure,
    timestamps: np.ndarray,
    multipliers: np.ndarray,
    field_symbol: str,
    title: str,
    style: PlotStyle | None = None,
) -> None:
    "Plots mean-subtracted real parts of `(x, y, z)` Liénard-Wiechert field multipliers."
    resolved_style = _resolve_style(style)
    ax = fig.add_subplot()
    _apply_titles(fig, ax, resolved_style, suptitle=title)
    comp_x, comp_y, comp_z = np.real(multipliers).T
    ax.plot(timestamps, comp_x - np.mean(comp_x), label=f"${field_symbol}_x$")
    ax.plot(timestamps, comp_y - np.mean(comp_y), label=f"${field_symbol}_y$")
    ax.plot(timestamps, comp_z - np.mean(comp_z), label=f"${field_symbol}_z$")
    _apply_axis_chrome(
        ax,
        resolved_style,
        xlabel="Proper time $\\tau$ [a.u.]",
        ylabel="Multiplier [a.u.]",
        grid=True,
        legend=True,
    )
    fig.tight_layout()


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
    panel_axes_pairs: list[tuple[Axes, Axes, str | None]] = []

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


@dataclass(frozen=True)
class EffectiveIntensityPlotData:
    """Self-contained array/metadata bundle for plotting incoming laser profiles
    and electron-felt intensity distributions on a uniform flat disk.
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
        line_area = ax_twin.plot(
            r_w0,
            area_pdf,
            color="#ff7f0e",
            linestyle="-.",
            linewidth=1.4,
            label=r"Disk area PDF $p(r/w_0)$",
        )
        _ = line_area
        ax_twin.set_ylim(0.0, max(float(np.max(area_pdf)) * 1.15, 0.1))
        _style_twin_axis(
            ax_twin,
            style,
            ylabel=r"Uniform disk radial PDF $p(r/w_0)$",
        )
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
    title: str = "Distribution of Felt Intensities",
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
        xlabel=r"Normalized felt intensity $I / I_{\max}$",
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
            f"{data.mode_label} Profile & Electron Felt Intensity on Uniform Disk "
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
    _maybe_colorbar(fig, sc, resolved_style, ax=ax_disk, label=r"Felt $I / I_{\max}$")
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
    """Plots the histogram of felt intensities, effective $a_{\\mathrm{rms}}$ distribution,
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
        xlabel=r"Felt $a_{\mathrm{rms}}$",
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
        xlabel=r"Normalized felt intensity $I / I_{\max}$",
        ylabel=r"$P(I_{\mathrm{felt}} \leq I)$",
        grid=True,
        grid_kwargs={"alpha": 0.35},
        legend=True,
        legend_kwargs={"loc": "lower right", "fontsize": 7.8, "framealpha": 0.9},
    )

    fig.tight_layout()
