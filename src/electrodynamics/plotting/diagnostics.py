from collections.abc import Sequence
from math import cos, sin

import numpy as np
from matplotlib.figure import Figure

from electrodynamics.analysis.angular_momentum import compute_oam_tilt_angle_chen
from electrodynamics.plotting.style import (
    PlotStyle,
    _apply_axis_chrome,
    _apply_titles,
    _resolve_style,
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

    collinear_dir = -p_re_dir
    ax.plot(
        [0, scale * collinear_dir[0]],
        [0, scale * collinear_dir[1]],
        "g--",
        lw=1.2,
        label=r"Collinear axis $-\mathbf{P}_{\mathrm{re}}$",
    )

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
