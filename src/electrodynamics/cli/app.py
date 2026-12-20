from math import degrees
from pathlib import Path
from typing import Annotated, Literal

import matplotlib.pyplot as plt
import numpy as np
import typer
from rich import print
from rich.panel import Panel
from rich.table import Table

from electrodynamics.analysis.angular_momentum import (
    compute_extended_oam_summary,
    compute_oam_per_photon,
    integrate_detector_oam_spectral_density,
)
from electrodynamics.analysis.lg_modes import (
    FitMethod,
    PhaseReference,
    analyze_run_lg_modes,
    compare_runs_multiplane_lg_modes,
    format_lg_analysis_report,
)
from electrodynamics.analysis.regime import format_regime_warnings
from electrodynamics.cli.overrides import apply_overrides, load_config_module
from electrodynamics.constants import au_energy_to_ev
from electrodynamics.detectors.placement import (
    AutoPlacement,
    format_detector_placement_report,
    recommend_detector_placement,
)
from electrodynamics.engine.config import SimulationKinematics
from electrodynamics.engine.observables import Detector2D, DetectorMultifreq
from electrodynamics.engine.runner import SimulationEngine
from electrodynamics.io.run_store import RunStore
from electrodynamics.io.serialization import from_json_compatible
from electrodynamics.jax_runtime import initialize_jax
from electrodynamics.plotting.auto import plot_run
from electrodynamics.plotting.lg_modes import plot_lg_multiplane_invariance
from electrodynamics.plotting.style import (
    PlotStyle,
    build_plot_style,
    parse_plot_formats,
    save_figure,
)

app = typer.Typer(
    name="edsim",
    help="Unified relativistic electrodynamics & laser-electron OAM scattering CLI.",
    no_args_is_help=True,
)


def _style_from_preset(preset: Literal["default", "paper"], formats: str) -> PlotStyle:
    parsed_formats = parse_plot_formats(formats)
    if preset == "paper":
        return build_plot_style(
            titles=False,
            axis_labels=True,
            colorbar=True,
            grid=False,
            legend=True,
            ticks=True,
            formats=parsed_formats,
        )
    return build_plot_style(formats=parsed_formats)


def _print_kinematics_panel(
    name: str, kin: SimulationKinematics, n_particles: int, n_steps: int
) -> None:
    table = Table(show_header=False, box=None, pad_edge=False)
    e_kev = au_energy_to_ev(kin.reflected_frequency_au) / 1e3
    table.add_row("Preset / Run", name)
    table.add_row(
        "Kinematics",
        f"gamma={kin.gamma:.4f}, beta={kin.beta:.6f}, "
        f"theta_in={degrees(kin.incidence_angle_rad):.2f} deg, "
        f"theta_re={degrees(kin.theta_re_rad):.3f} deg",
    )
    table.add_row(
        "Doppler shift",
        f"D={kin.doppler_factor:.3f}x (dressed {kin.dressed_doppler_factor:.3f}x), "
        f"hbar*omega_1={e_kev:.4f} keV",
    )
    table.add_row("Discretization", f"num_particles={n_particles}, num_steps={n_steps}")
    print(Panel(table, title="Simulation Summary", expand=False))


@app.command()
def inspect(
    config_path: Annotated[
        Path,
        typer.Argument(help="Path to a Python config file defining build_config()."),
    ],
    sets: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="Override config fields, e.g. --set target.geometry.num_particles=512",
        ),
    ] = None,
) -> None:
    """Loads and resolves a config preset, printing kinematics, placement, and regime checks."""
    cfg = load_config_module(config_path)
    if sets:
        cfg = apply_overrides(cfg, sets)
    resolved, ctx = cfg.resolve()
    kin = ctx.kinematics

    n_particles = getattr(resolved.target.geometry, "num_particles", 1)
    _print_kinematics_panel(resolved.name, kin, n_particles, resolved.time.num_steps)

    report = resolved.check_regime_validity()
    if report is not None and report.has_warnings:
        print(f"[bold yellow]{format_regime_warnings(report)}[/bold yellow]")
    elif report is not None:
        print("[green]Regime validity check passed with no warnings.[/green]")

    primary = resolved.fields.primary_pulse()
    bunch_radius = resolved.target.geometry.characteristic_radius()
    bunch_thickness = resolved.target.geometry.characteristic_thickness()
    for obs in cfg.observables:
        if isinstance(obs, (Detector2D, DetectorMultifreq)) and isinstance(
            obs.placement, AutoPlacement
        ):
            assert bunch_radius is not None
            rec = recommend_detector_placement(
                primary.beam,
                kin.gamma,
                bunch_radius=max(bunch_radius, primary.beam.wavelength * 0.1),
                pulse_parameters=primary.envelope,
                incidence_angle=primary.incidence_angle,
                bunch_thickness=bunch_thickness,
                containment_fraction=obs.placement.containment_fraction,
                min_rayleighs=obs.placement.min_rayleighs,
                fixed_distance_m=obs.placement.fixed_distance_m,
                detector_shape=obs.placement.shape,
                margin_factor=obs.placement.margin_factor,
            )
            print(format_detector_placement_report(rec))
            break

    obs_names = ", ".join(type(obs).__name__ for obs in resolved.observables) or "none"
    print(f"Active observables: [cyan]{obs_names}[/cyan]")


@app.command()
def run(
    config_path: Annotated[
        Path,
        typer.Argument(help="Path to a Python config file defining build_config()."),
    ],
    sets: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="Override config fields, e.g. --set target.geometry.num_particles=512",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Explicit run directory path (bypasses runs/<name>/<tag> layout).",
        ),
    ] = None,
    run_tag: Annotated[
        str | None,
        typer.Option("--run-tag", help="Optional tag under runs/<name>/<run_tag>."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            help="Overwrite existing 'latest' run directory under runs/<name>/.",
        ),
    ] = False,
    no_plots: Annotated[
        bool,
        typer.Option(
            "--no-plots", help="Skip automatic plot generation after simulation."
        ),
    ] = False,
    formats: Annotated[
        str,
        typer.Option(
            "--formats",
            help="Comma-separated plot output formats (e.g. 'pdf' or 'png,pdf').",
        ),
    ] = "pdf",
    style: Annotated[
        Literal["default", "paper"],
        typer.Option("--style", help="Plot chrome preset: 'default' or 'paper'."),
    ] = "default",
    extended_oam: Annotated[
        bool,
        typer.Option(
            "--extended-oam",
            help="Generate non-collinear OAM tilt diagnostics and STOV plots.",
        ),
    ] = False,
    lg_modes: Annotated[
        bool,
        typer.Option(
            "--lg-modes/--no-lg-modes",
            help="Run circular Laguerre-Gauss mode decomposition and generate LG plots.",
        ),
    ] = False,
    lg_spherical_correction: Annotated[
        bool,
        typer.Option(
            "--lg-spherical-correction/--no-lg-spherical-correction",
            help="Subtract the origin-centered spherical wave carrier before LG mode decomposition (default on).",
        ),
    ] = True,
) -> None:
    """Runs a simulation from a Python config file and saves observables, summaries, and plots."""
    cfg = load_config_module(config_path)
    extra_sets = list(sets or [])
    if run_tag is not None:
        extra_sets.append(f"run.run_tag={run_tag}")
    if overwrite:
        extra_sets.append("run.overwrite=true")
    if extra_sets:
        cfg = apply_overrides(cfg, extra_sets)

    initialize_jax()
    result = SimulationEngine.run(cfg, save=True, output_dir=output_dir)
    assert result.run_store is not None
    run_path = result.run_store.root

    n_particles = len(result.initial_positions)
    _print_kinematics_panel(
        result.config.name, result.kinematics, n_particles, result.config.time.num_steps
    )
    print(
        f"[bold green]Simulation completed in {result.wall_time_seconds:.2f}s -> {run_path}[/bold green]"
    )

    lg_phase_ref: PhaseReference = (
        "spherical-subtracted" if lg_spherical_correction else "planar"
    )
    if no_plots and lg_modes and result.run_store.has_observable("detector_2d"):
        lg_report = analyze_run_lg_modes(
            result.run_store, phase_reference=lg_phase_ref, save=True
        )
        print(format_lg_analysis_report(lg_report))

    if not no_plots:
        plot_style = _style_from_preset(style, formats)
        stems = plot_run(
            run_path,
            style=plot_style,
            formats=plot_style.formats,
            extended_oam=extended_oam,
            lg_modes=lg_modes,
            lg_phase_reference=lg_phase_ref,
        )
        print(
            f"[bold green]Generated {len(stems)} plot(s) in {result.run_store.plots_dir}[/bold green]"
        )


@app.command()
def plot(
    run_dir: Annotated[
        Path,
        typer.Argument(
            help="Existing run directory containing config.json or summary JSON."
        ),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Destination directory for plots (defaults to run/plots).",
        ),
    ] = None,
    formats: Annotated[
        str,
        typer.Option(
            "--formats",
            help="Comma-separated output formats (e.g. 'pdf' or 'png,pdf').",
        ),
    ] = "pdf",
    style: Annotated[
        Literal["default", "paper"],
        typer.Option("--style", help="Plot chrome preset: 'default' or 'paper'."),
    ] = "default",
    extended_oam: Annotated[
        bool,
        typer.Option(
            "--extended-oam",
            help="Also generate non-collinear OAM tilt diagnostics and STOV plots.",
        ),
    ] = False,
    lg_modes: Annotated[
        bool,
        typer.Option(
            "--lg-modes/--no-lg-modes",
            help="Also generate Laguerre-Gauss modal spectrum and field reconstruction plots.",
        ),
    ] = False,
    lg_spherical_correction: Annotated[
        bool,
        typer.Option(
            "--lg-spherical-correction/--no-lg-spherical-correction",
            help="Subtract the origin-centered spherical wave carrier before LG mode decomposition (default on).",
        ),
    ] = True,
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Regenerate plots even if target files already exist."
        ),
    ] = False,
) -> None:
    """Generates figures from a saved simulation run directory."""
    plot_style = _style_from_preset(style, formats)
    lg_phase_ref: PhaseReference = (
        "spherical-subtracted" if lg_spherical_correction else "planar"
    )
    stems = plot_run(
        run_dir,
        output_dir=output_dir,
        style=plot_style,
        formats=plot_style.formats,
        extended_oam=extended_oam,
        lg_modes=lg_modes,
        lg_phase_reference=lg_phase_ref,
        force=force,
    )
    dest = (run_dir / "plots") if output_dir is None else output_dir
    print(f"[bold green]Generated {len(stems)} plot(s) in {dest}[/bold green]")


@app.command()
def analyze(
    run_dir: Annotated[
        Path, typer.Argument(help="Existing RunStore directory containing config.json.")
    ],
    extended_oam: Annotated[
        bool,
        typer.Option(
            "--extended-oam",
            help="Compute non-collinear OAM decomposition summary and save summaries/extended_oam.json.",
        ),
    ] = False,
    lg_modes: Annotated[
        bool,
        typer.Option(
            "--lg-modes/--no-lg-modes",
            help="Decompose scattered detector field into circular LG modes and save summaries/lg_decomposition.json.",
        ),
    ] = False,
    lg_p_max: Annotated[
        int,
        typer.Option("--lg-p-max", help="Maximum radial index p for LG decomposition."),
    ] = 8,
    lg_l_max: Annotated[
        int,
        typer.Option(
            "--lg-l-max", help="Maximum |l| azimuthal index for LG decomposition."
        ),
    ] = 6,
    lg_fit_method: Annotated[
        FitMethod,
        typer.Option(
            "--lg-fit-method",
            help="Basis parameter estimator: 'optimize', 'moments', or 'analytical'.",
        ),
    ] = "optimize",
    lg_fit_center: Annotated[
        bool,
        typer.Option(
            "--lg-fit-center/--no-lg-fit-center",
            help="Fit beam transverse centroid (x0, y0) alongside waist and curvature.",
        ),
    ] = False,
    lg_least_squares: Annotated[
        bool,
        typer.Option(
            "--lg-least-squares/--no-lg-least-squares",
            help="Use SVD least-squares solver instead of direct orthonormal projection (for clipped apertures).",
        ),
    ] = False,
    lg_spherical_correction: Annotated[
        bool,
        typer.Option(
            "--lg-spherical-correction/--no-lg-spherical-correction",
            help="Subtract the origin-centered spherical wave carrier before LG mode decomposition (default on).",
        ),
    ] = True,
    lg_phase_ref: Annotated[
        PhaseReference | None,
        typer.Option(
            "--lg-phase-ref",
            help="Explicit phase reference override: 'spherical-subtracted' or 'planar'.",
        ),
    ] = None,
    compare_plane: Annotated[
        list[Path] | None,
        typer.Option(
            "--compare-plane",
            help="Additional saved run directory at another axial distance for multi-plane Gouy invariance checks.",
        ),
    ] = None,
) -> None:
    """Prints energy, OAM, and regime validity diagnostics from a saved RunStore."""
    store = RunStore.open(run_dir)
    raw = store.load_config()
    cfg = from_json_compatible(raw["config"])
    kin = from_json_compatible(raw["kinematics"])

    n_particles = getattr(cfg.target.geometry, "num_particles", 1)
    _print_kinematics_panel(cfg.name, kin, n_particles, cfg.time.num_steps)

    if store.has_summary("regime"):
        regime = store.load_summary("regime")
        warnings = regime.get("warnings", [])
        if warnings:
            for w in warnings:
                print(
                    f"[bold yellow][{str(w['severity']).upper()}:{w['code']}][/bold yellow] {w['message']}"
                )
        else:
            print("[green]Regime summary: no warnings.[/green]")

    if store.has_summary("energy"):
        energy = store.load_summary("energy")
        print(
            f"[cyan]Energy transfer ({energy.get('energy_method', 'n/a')}):[/cyan] "
            f"U_det={energy.get('detector_energy_au', 0.0):.4e} a.u., "
            f"U_inc={energy.get('incident_energy_au', 0.0):.4e} a.u., "
            f"reflectivity={energy.get('energy_reflectivity', 0.0):.4e}"
        )

    if store.has_observable("detector_2d"):
        det = store.load_observable("detector_2d")
        coords = np.asarray(det["local_coords_2d"])
        det_E = np.asarray(det["electric_field"])
        dL_z = np.asarray(det["dL_z"])
        freq = float(det["frequency"])
        weights = (
            np.asarray(det["area_weights_2d"]) if "area_weights_2d" in det else None
        )
        total_dlz = integrate_detector_oam_spectral_density(
            coords, dL_z, area_weights=weights
        )
        l_lab = compute_oam_per_photon(
            coords, det_E, dL_z, freq, propagation_sign=1, area_weights=weights
        )
        l_beam = compute_oam_per_photon(
            coords, det_E, dL_z, freq, propagation_sign=-1, area_weights=weights
        )
        print(
            f"[cyan]Detector OAM:[/cyan] dL_z/domega={total_dlz:.4e}, "
            f"<l>_lab={l_lab:.4f}, <l>_beam={l_beam:.4f}"
        )

    if extended_oam:
        summary = compute_extended_oam_summary(store)
        print(
            "[bold green]Extended OAM summary saved to "
            f"{store.summaries_dir / 'extended_oam.json'}:[/bold green] "
            f"theta_tilt={summary['noncollinearity_angle_deg']:.2f} deg, "
            f"phi_tilt={summary['pulse_front_tilt_angle_deg']:.2f} deg, "
            f"J_perp/|J_par|={summary['transverse_to_longitudinal_ratio']:.4f}"
        )

    if lg_modes or compare_plane:
        proj_method = "least-squares" if lg_least_squares else "projection"
        resolved_phase_ref: PhaseReference = (
            lg_phase_ref
            if lg_phase_ref is not None
            else ("spherical-subtracted" if lg_spherical_correction else "planar")
        )
        if compare_plane:
            reports, multiplane = compare_runs_multiplane_lg_modes(
                [store, *compare_plane],
                save_to=store,
                save_individual=True,
                p_max=lg_p_max,
                l_max=lg_l_max,
                fit_method=lg_fit_method,
                fit_center=lg_fit_center,
                projection_method=proj_method,
                phase_reference=resolved_phase_ref,
            )
            print(format_lg_analysis_report(reports[0], multiplane=multiplane))
            store.plots_dir.mkdir(parents=True, exist_ok=True)
            fig = plt.figure(dpi=200)
            plot_lg_multiplane_invariance(fig, multiplane)
            multi_stem = store.plots_dir / "lg_multiplane_invariance"
            save_figure(fig, multi_stem, formats=("pdf",))
            print(
                "[bold green]LG decomposition & multi-plane invariance saved to "
                f"{store.summaries_dir / 'lg_multiplane.json'}[/bold green]"
            )
        else:
            lg_report = analyze_run_lg_modes(
                store,
                p_max=lg_p_max,
                l_max=lg_l_max,
                fit_method=lg_fit_method,
                fit_center=lg_fit_center,
                projection_method=proj_method,
                phase_reference=resolved_phase_ref,
                save=True,
            )
            print(format_lg_analysis_report(lg_report))
            print(
                "[bold green]LG decomposition saved to "
                f"{store.summaries_dir / 'lg_decomposition.json'}[/bold green]"
            )
