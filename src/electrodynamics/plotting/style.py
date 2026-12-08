from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D, proj3d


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
    stem.parent.mkdir(parents=True, exist_ok=True)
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
