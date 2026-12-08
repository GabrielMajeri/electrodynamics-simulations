"""Visual and numerical exploration of the effective laser intensity distribution
experienced by electrons uniformly distributed on a flat disk perpendicular
to an incoming Laguerre-Gauss (or Gaussian) laser beam.
"""

from datetime import UTC, datetime
from math import pi
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import typer
from rich import print

from electrodynamics.analysis.effective_intensity import (
    analyze_disk_effective_intensity,
    format_disk_intensity_report,
)
from electrodynamics.constants import (
    DEFAULT_LASER_FREQUENCY,
    ELECTRON_CHARGE,
    ELECTRON_MASS,
    SPEED_OF_LIGHT,
)
from electrodynamics.io.run_store import (
    prepare_run_directory,
    resolve_existing_run_directory,
)
from electrodynamics.io.serialization import save_json
from electrodynamics.optics.beams import GaussianBeam, LaguerreGaussBeam
from electrodynamics.optics.polarization import get_polarization_by_name
from electrodynamics.plotting.scaling import plot_effective_intensity_run
from electrodynamics.plotting.style import build_plot_style

c = SPEED_OF_LIGHT
m_e = ELECTRON_MASS
q = ELECTRON_CHARGE


def main(
    beam_type: Annotated[
        Literal["lg", "gaussian"],
        typer.Option(help="Incoming beam profile type: 'lg' or 'gaussian'"),
    ] = "lg",
    radial_index: Annotated[
        int,
        typer.Option(
            "--radial-index",
            "-p",
            help="Laguerre-Gauss radial index p >= 0 (ignored for gaussian)",
        ),
    ] = 2,
    azimuthal_index: Annotated[
        int,
        typer.Option(
            "--azimuthal-index",
            "-l",
            help="Laguerre-Gauss azimuthal index l (topological charge; ignored for gaussian)",
        ),
    ] = -2,
    a_0: Annotated[
        float,
        typer.Option(help="Normalized laser vector potential amplitude a_0"),
    ] = 0.1,
    laser_frequency: Annotated[
        float,
        typer.Option(help="Laser angular frequency omega_0 in atomic units"),
    ] = DEFAULT_LASER_FREQUENCY,
    waist_radius_lambda: Annotated[
        float,
        typer.Option(
            help="Beam waist radius w_0 in units of laser wavelength lambda_0"
        ),
    ] = 75.0,
    polarization: Annotated[
        str,
        typer.Option(
            help="Beam polarization ('right-circular', 'left-circular', 'linear-x', 'linear-y')"
        ),
    ] = "right-circular",
    disk_radius_w0: Annotated[
        float,
        typer.Option(
            help="Electron flat disk radius in units of waist radius w_0 (overridden by --disk-radius-lambda)"
        ),
    ] = 2.5,
    disk_radius_lambda: Annotated[
        float | None,
        typer.Option(
            help="Optional electron flat disk radius in units of lambda_0 (overrides --disk-radius-w0)"
        ),
    ] = None,
    z_position_zr: Annotated[
        float,
        typer.Option(
            help="Longitudinal plane z of the flat disk in units of Rayleigh range z_R (overridden by --z-position-lambda)"
        ),
    ] = 0.0,
    z_position_lambda: Annotated[
        float | None,
        typer.Option(
            help="Optional longitudinal plane z of the flat disk in units of lambda_0 (overrides --z-position-zr)"
        ),
    ] = None,
    num_electrons: Annotated[
        int,
        typer.Option(help="Number of electrons uniformly distributed on the flat disk"),
    ] = 50_000,
    sampling_method: Annotated[
        Literal["random", "fibonacci", "polar-grid"],
        typer.Option(
            help="Disk electron sampling scheme: 'random' (uniform Monte Carlo), 'fibonacci', or 'polar-grid'"
        ),
    ] = "random",
    seed: Annotated[
        int,
        typer.Option(help="Random seed used when sampling_method='random'"),
    ] = 42,
    num_bins: Annotated[
        int,
        typer.Option(help="Number of bins in the felt-intensity histograms"),
    ] = 60,
    grid_size: Annotated[
        int,
        typer.Option(
            help="2D grid resolution per axis for plotting the laser beam profile"
        ),
    ] = 256,
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Overwrite the 'latest' run directory instead of creating a timestamped one"
        ),
    ] = False,
    run_tag: Annotated[
        str,
        typer.Option(
            help="Optional custom run directory name under runs/effective_laser_intensity/"
        ),
    ] = "",
    output_dir: Annotated[
        Path | None,
        typer.Option(help="Optional explicit output directory (bypasses runs/ layout)"),
    ] = None,
    plot_only: Annotated[
        bool,
        typer.Option(
            "--plot-only",
            rich_help_panel="Plotting",
            help="Skip evaluation and regenerate plots from an existing run directory",
        ),
    ] = False,
    run_dir: Annotated[
        Path | None,
        typer.Option(
            rich_help_panel="Plotting",
            help="Existing run directory to read when --plot-only is set",
        ),
    ] = None,
    plot_output_dir: Annotated[
        Path | None,
        typer.Option(
            rich_help_panel="Plotting",
            help="Optional output directory for generated plots (defaults to the run directory)",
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
            help="Include x/y axis labels",
        ),
    ] = True,
    plot_colorbar: Annotated[
        bool,
        typer.Option(
            "--plot-colorbar/--no-plot-colorbar",
            rich_help_panel="Plotting",
            help="Include colorbars on 2D colormaps",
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
    """Computes and plots the incoming Laguerre-Gauss (or Gaussian) laser intensity
    profile alongside the distribution/histogram of effective intensities perceived by
    electrons uniformly distributed across a perpendicular flat disk.
    """
    plot_style = build_plot_style(
        titles=plot_titles,
        axis_labels=plot_axis_labels,
        colorbar=plot_colorbar,
        grid=plot_grid,
        legend=plot_legend,
        ticks=plot_ticks,
        formats=plot_formats,
    )

    if plot_only:
        target_run_dir = resolve_existing_run_directory(
            "effective_laser_intensity",
            run_dir=run_dir,
            overwrite=overwrite,
            run_tag=run_tag,
        )
        generated = plot_effective_intensity_run(
            target_run_dir,
            output_dir=plot_output_dir,
            style=plot_style,
            num_bins=num_bins,
        )
        dest = target_run_dir if plot_output_dir is None else plot_output_dir
        print(f"[bold green]Regenerated {len(generated)} plots in {dest}[/bold green]")
        return

    if radial_index < 0:
        raise typer.BadParameter(f"radial_index must be >= 0, got {radial_index}")
    if waist_radius_lambda <= 0.0:
        raise typer.BadParameter(
            f"waist_radius_lambda must be positive, got {waist_radius_lambda}"
        )
    if num_bins < 5:
        raise typer.BadParameter(f"num_bins must be >= 5, got {num_bins}")

    laser_wavelength = (2.0 * pi * c) / laser_frequency
    waist_radius = waist_radius_lambda * laser_wavelength
    rayleigh_range = (pi * (waist_radius**2)) / laser_wavelength
    amplitude = a_0 * m_e * c * laser_frequency / abs(q)
    pol_obj, _ = get_polarization_by_name(polarization)

    if beam_type == "lg":
        laser_parameters: GaussianBeam | LaguerreGaussBeam = LaguerreGaussBeam(
            frequency=laser_frequency,
            amplitude=amplitude,
            polarization=pol_obj,
            waist_radius=waist_radius,
            radial_index=radial_index,
            azimuthal_index=azimuthal_index,
        )
    else:
        laser_parameters = GaussianBeam(
            frequency=laser_frequency,
            amplitude=amplitude,
            polarization=pol_obj,
            waist_radius=waist_radius,
        )

    disk_radius = (
        disk_radius_lambda * laser_wavelength
        if disk_radius_lambda is not None
        else disk_radius_w0 * waist_radius
    )
    z_position = (
        z_position_lambda * laser_wavelength
        if z_position_lambda is not None
        else z_position_zr * rayleigh_range
    )

    analysis = analyze_disk_effective_intensity(
        laser_parameters,
        disk_radius=disk_radius,
        a_0=a_0,
        num_electrons=num_electrons,
        z_position=z_position,
        sampling_method=sampling_method,
        seed=seed,
        grid_size=grid_size,
    )

    if output_dir is not None:
        output_directory = output_dir
        output_directory.mkdir(parents=True, exist_ok=True)
    else:
        output_directory = prepare_run_directory(
            "effective_laser_intensity",
            datetime.now(UTC),
            overwrite=overwrite,
            run_tag=run_tag,
        )

    configuration = {
        "beam_type": beam_type,
        "laser_parameters": laser_parameters,
        "polarization_name": polarization,
        "a_0": a_0,
        "disk_radius_au": disk_radius,
        "disk_radius_w0": disk_radius / waist_radius,
        "disk_radius_lambda": disk_radius / laser_wavelength,
        "z_position_au": z_position,
        "z_position_zr": z_position / rayleigh_range,
        "num_electrons": num_electrons,
        "sampling_method": sampling_method,
        "seed": seed,
        "num_bins": num_bins,
        "grid_size": grid_size,
    }
    save_json(output_directory / "configuration.json", configuration)

    summary_dict = analysis.to_summary_dict()
    save_json(output_directory / "effective_intensity_summary.json", summary_dict)

    np.savez(
        output_directory / "effective_intensity_data.npz",
        grid_x=analysis.grid_x,
        grid_y=analysis.grid_y,
        grid_intensity_rel=analysis.grid_intensity_rel,
        radial_profile_r=analysis.radial_profile_r,
        radial_profile_intensity_rel=analysis.radial_profile_intensity_rel,
        radial_profile_a_rms=analysis.radial_profile_a_rms,
        ring_peak_radii=analysis.ring_peak_radii,
        ring_peak_intensities_rel=analysis.ring_peak_intensities_rel,
        null_radii=analysis.null_radii,
        electron_positions_3d=analysis.electron_positions_3d,
        electron_radii=analysis.electron_radii,
        electron_intensity_rel=analysis.electron_intensity_rel,
        electron_intensity_norm_i0=analysis.electron_intensity_norm_i0,
        electron_intensity_w_cm2=analysis.electron_intensity_w_cm2,
        electron_a_rms=analysis.electron_a_rms,
        continuum_quad_intensity_rel=analysis.continuum_quad_intensity_rel,
        continuum_quad_a_rms=analysis.continuum_quad_a_rms,
        continuum_cdf_intensity_rel=analysis.continuum_cdf_intensity_rel,
        continuum_cdf_prob=analysis.continuum_cdf_prob,
    )

    generated = plot_effective_intensity_run(
        output_directory,
        output_dir=plot_output_dir,
        style=plot_style,
        num_bins=num_bins,
    )

    print(format_disk_intensity_report(analysis))
    print(
        f"\n[bold green]Saved summary, arrays, and {len(generated)} plots to {output_directory}[/bold green]"
    )


if __name__ == "__main__":
    typer.run(main)
