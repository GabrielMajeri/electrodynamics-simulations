from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from electrodynamics.analysis.angular_momentum import (
    compute_particle_angular_momentum_z,
)
from electrodynamics.constants import ELECTRON_REST_ENERGY_MEV, SPEED_OF_LIGHT
from electrodynamics.detectors.geometries import DetectorGeometry, DiskDetector
from electrodynamics.plotting.style import (
    Arrow3D,
    PlotStyle,
    _apply_axis_chrome,
    _apply_titles,
    _maybe_colorbar,
    _resolve_style,
    save_figure,
)


class SnapshotLike(Protocol):
    "Structural interface for particle state snapshot records."

    time: float
    positions: np.ndarray
    momenta: np.ndarray


def plot_particle_positions(
    fig: Figure,
    positions: np.ndarray,
    style: PlotStyle | None = None,
) -> None:
    resolved_style = _resolve_style(style)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=3, rasterized=True)  # pyright: ignore[reportArgumentType]
    _apply_axis_chrome(
        ax1,
        resolved_style,
        xlabel="$x$",
        ylabel="$y$",
        zlabel="$z$",
        grid=False,
    )

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(positions[:, 0], positions[:, 1], s=3, rasterized=True)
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
    detector_parameters: DetectorGeometry,
    detector_positions: np.ndarray,
    style: PlotStyle | None = None,
) -> None:
    resolved_style = _resolve_style(style)
    assert len(positions) == len(momenta), (
        "Positions and momenta arrays should correspond to the same number of particles"
    )
    num_particles = len(positions)
    if num_particles > 1024:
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
    if isinstance(detector_parameters, DiskDetector) or getattr(
        detector_parameters, "is_polar", False
    ):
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

    ax0 = axes[0]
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
    ax0.scatter(
        z_norm, r_norm, s=4, alpha=0.6, color="red", label="Electrons", rasterized=True
    )
    _apply_axis_chrome(
        ax0,
        resolved_style,
        xlabel="$z / \\lambda_0$",
        ylabel="$r / \\lambda_0$",
        grid=True,
        legend=True,
        legend_kwargs={"loc": "upper right"},
    )

    ax1 = axes[1]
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
        rasterized=True,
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
        rasterized=True,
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
        rasterized=True,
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


def save_nanofiber_snapshot_plots(
    output_directory: Path,
    snapshots: Sequence[SnapshotLike | Any],
    laser_wavelength: float,
    fiber_radius: float,
    fiber_length: float,
    waist_radius: float,
    j_z: int,
    style: PlotStyle | None = None,
) -> None:
    """Generates and saves spatial microbunching, longitudinal phase-space,
    and transverse profile plots for each recorded nanofiber snapshot.
    Expects ``snap.time`` in laser periods ``t / T_0``.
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
    timestamps: np.ndarray | None = None,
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
        t_axis = (
            timestamps
            if timestamps is not None
            else np.linspace(0, t_final_periods * laser_period, len(total_lz))
        )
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
