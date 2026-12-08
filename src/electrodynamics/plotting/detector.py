from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from electrodynamics.analysis.angular_momentum import (
    integrate_detector_oam_spectral_density,
)
from electrodynamics.detectors.geometries import (
    DetectorGeometry,
    DiskDetector,
    compute_disk_radial_quadrature,
)
from electrodynamics.plotting.style import (
    PlotStyle,
    _apply_axis_chrome,
    _apply_titles,
    _maybe_colorbar,
    _resolve_style,
    save_figure,
)


def _infer_is_polar_grid(
    detector_positions: np.ndarray,
    detector_parameters: DetectorGeometry | None = None,
) -> bool:
    if detector_parameters is not None:
        return isinstance(detector_parameters, DiskDetector) or getattr(
            detector_parameters, "is_polar", False
        )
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
    detector_parameters: DetectorGeometry | None = None,
) -> np.ndarray:
    if isinstance(detector_parameters, DiskDetector):
        return detector_parameters.area_weights()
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
        X_edge,
        Y_edge,
        values,
        shading="flat",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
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
    detector_parameters: DetectorGeometry | None = None,
) -> np.ndarray | None:
    """Infers area quadrature weights when `detector_parameters` or polar geometry is present."""
    if detector_parameters is not None:
        return detector_parameters.area_weights()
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
    detector_parameters: DetectorGeometry | None = None,
):
    """Renders a 2D detector scalar map onto `ax`, automatically handling rectangular
    (`imshow`) and circular disk (`pcolormesh`) geometries scaled by `scale`.
    """
    if _infer_is_polar_grid(detector_positions, detector_parameters):
        disk_radius = (
            detector_parameters.radius
            if isinstance(detector_parameters, DiskDetector)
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
        values_2d.T,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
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
    detector_parameters: DetectorGeometry | None = None,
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
    detector_parameters: DetectorGeometry | None = None,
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
    detector_parameters: DetectorGeometry | None = None,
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
    detector_parameters: DetectorGeometry | None = None,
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
                data,
                cmap=cmap,
                origin="lower",
                extent=extent,
                vmin=-vmax,
                vmax=vmax,
                rasterized=True,
            )
        else:
            image = ax.imshow(
                data, cmap=cmap, origin="lower", extent=extent, rasterized=True
            )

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
    detector_parameters: DetectorGeometry,
    waist_radius: float,
    formats: Sequence[str] | None = None,
    local_coords_2d: np.ndarray | None = None,
    style: PlotStyle | None = None,
) -> None:
    "Saves individual `E_x`, `E_y`, `E_z`, and `|E|` detector field maps."
    resolved_style = _resolve_style(style)
    target_formats = tuple(formats) if formats is not None else resolved_style.formats

    if isinstance(detector_parameters, DiskDetector):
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
