"""Extended diagnostics for orbital angular momentum (OAM) and linear momentum (LM)
non-collinearity in oblique reflection from a relativistic flying mirror.

Following Chen et al., Scientific Reports 12:12524 (2022).
"""

from pathlib import Path
from typing import Annotated

import typer

from electrodynamics.angular_momentum import compute_oam_tilt_angle_chen
from electrodynamics.plotting import build_plot_style
from electrodynamics.run_plots import plot_extended_oam_run

__all__ = ["compute_oam_tilt_angle_chen", "generate_extended_diagnostics"]


def generate_extended_diagnostics(
    run_dir: Annotated[
        Path, typer.Argument(help="Directory containing the simulation run data.")
    ],
    output_dir: Annotated[
        Path | None,
        typer.Argument(
            help="Directory where to save the output files (by default, same as input directory)."
        ),
    ] = None,
    plot_titles: Annotated[
        bool,
        typer.Option(
            "--plot-titles/--no-plot-titles",
            rich_help_panel="Plotting",
            help="Include figure titles and suptitles",
        ),
    ] = True,
    plot_axis_labels: Annotated[
        bool,
        typer.Option(
            "--plot-axis-labels/--no-plot-axis-labels",
            rich_help_panel="Plotting",
            help="Include x/y/z axis labels",
        ),
    ] = True,
    plot_colorbar: Annotated[
        bool,
        typer.Option(
            "--plot-colorbar/--no-plot-colorbar",
            rich_help_panel="Plotting",
            help="Include colorbars on color-mapped plots",
        ),
    ] = True,
    plot_grid: Annotated[
        bool,
        typer.Option(
            "--plot-grid/--no-plot-grid",
            rich_help_panel="Plotting",
            help="Include coordinate grids where applicable",
        ),
    ] = True,
    plot_legend: Annotated[
        bool,
        typer.Option(
            "--plot-legend/--no-plot-legend",
            rich_help_panel="Plotting",
            help="Include legends where applicable",
        ),
    ] = True,
    plot_ticks: Annotated[
        bool,
        typer.Option(
            "--plot-ticks/--no-plot-ticks",
            rich_help_panel="Plotting",
            help="Include axis ticks and tick labels",
        ),
    ] = True,
    plot_formats: Annotated[
        str,
        typer.Option(
            rich_help_panel="Plotting",
            help="Comma-separated output formats (e.g. 'pdf' or 'pdf,png')",
        ),
    ] = "pdf",
) -> None:
    """Loads the simulation run data and generates standalone diagnostics for
    OAM and LM non-collinearity.
    """
    resolved_output_dir = run_dir if output_dir is None else output_dir
    style = build_plot_style(
        titles=plot_titles,
        axis_labels=plot_axis_labels,
        colorbar=plot_colorbar,
        grid=plot_grid,
        legend=plot_legend,
        ticks=plot_ticks,
        formats=plot_formats,
    )
    summary_data = plot_extended_oam_run(
        run_dir, output_dir=resolved_output_dir, style=style, save_summary=True
    )

    print(f"Generated extended diagnostics in {resolved_output_dir}")
    print(
        f"  Reflection angle theta_re = {summary_data['reflection_angle_deg']:.2f} deg"
    )
    print(
        f"  Pulse-front tilt phi     = {summary_data['pulse_front_tilt_angle_deg']:.2f} deg"
    )
    print(
        f"  OAM non-collinearity Theta = {summary_data['noncollinearity_angle_deg']:.2f} deg "
        f"({summary_data['noncollinearity_angle_rad']:.4f} rad)"
    )
    print(
        f"  Transverse / Longitudinal ratio tan(Theta) = {summary_data['transverse_to_longitudinal_ratio']:.4f}"
    )


if __name__ == "__main__":
    typer.run(generate_extended_diagnostics)
