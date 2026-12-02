import csv
from dataclasses import asdict
from datetime import UTC, datetime
from math import cos, pi, radians, sin, sqrt
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any, Literal

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import matplotlib.pyplot as plt
import numpy as np
import typer
from jax.sharding import PartitionSpec as P
from rich import print

from electrodynamics.beams import LaguerreGaussBeamParameters
from electrodynamics.constants import (
    DEFAULT_LASER_FREQUENCY,
    ELECTRON_CHARGE,
    ELECTRON_MASS,
    SPEED_OF_LIGHT,
    au_length_to_meters,
)
from electrodynamics.detector import (
    DetectorGrid,
    DetectorShape,
    RadialSampling,
    build_detector_grid,
    create_detector_parameters,
    project_fields_to_detector_frame,
)
from electrodynamics.fields import compute_coherent_detector_fields_multifreq
from electrodynamics.initial_conditions import (
    generate_initial_particle_momenta_moving_towards_laser,
    generate_initial_positions_on_thin_sheet,
    to_position_four_vectors,
)
from electrodynamics.integrate import integration_step_rk4_lab_time
from electrodynamics.jax import initialize_jax, iterate_sharded_particle_batches
from electrodynamics.plotting import (
    PlotStyle,
    build_plot_style,
    plot_cone_radial_cross_section,
    plot_detector_placement_nomogram,
    plot_radiation_scaling_sweep,
    save_figure,
)
from electrodynamics.polarization import get_polarization_by_name
from electrodynamics.pulse import CosineSquaredPulseParameters
from electrodynamics.scaling import (
    check_regime_validity,
    compute_hankel_diffraction,
    compute_lg_encircled_energy_cdf,
    compute_lg_radial_envelope,
    compute_paraxial_scaling,
    fit_cone_scaling_power_law,
    fit_nonlinear_a0_correction,
    format_detector_placement_report,
    format_regime_warnings,
    measure_radiation_cone,
    recommend_detector_placement,
)
from electrodynamics.serialization import (
    load_json,
    prepare_output_directory,
    resolve_existing_run_directory,
    save_json,
)

c = SPEED_OF_LIGHT
m_e = ELECTRON_MASS
q = ELECTRON_CHARGE

type SweepKind = Literal[
    "gamma",
    "waist",
    "mode",
    "a0",
    "distance",
    "bunch-radius",
    "thickness",
    "placement",
]

type IterationState = tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]


@jax.shard_map(
    in_specs=(P("i"),) * 2 + (None,) * 8,
    out_specs=(P(), P()),
)
def _integrate_particles_coherent_detector(
    initial_positions: jax.Array,
    initial_momenta: jax.Array,
    start_time: jdc.Static[float],
    end_time: jdc.Static[float],
    time_step: jdc.Static[float],
    laser_parameters: jdc.Static[LaguerreGaussBeamParameters],
    pulse_parameters: jdc.Static[CosineSquaredPulseParameters],
    incidence_angle: jdc.Static[float],
    central_frequency: jdc.Static[float],
    detector_positions: jdc.Static[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Integrates electron trajectories in lab time and accumulates coherent
    scattered E and B fields at `central_frequency` over `detector_positions`.
    """
    num_detector_points = len(detector_positions)
    freq_arr = jnp.asarray([central_frequency], dtype=jnp.float64)

    det_e = jax.lax.pcast(
        jnp.zeros((num_detector_points, 3), dtype=jnp.complex128), "i", to="varying"
    )
    det_b = jax.lax.pcast(
        jnp.zeros((num_detector_points, 3), dtype=jnp.complex128), "i", to="varying"
    )
    num_time_steps = round((end_time - start_time) / time_step)

    def scan_fn(u: IterationState, _: None) -> tuple[IterationState, None]:
        pos, mom, acc_e, acc_b = u
        new_pos, new_mom = integration_step_rk4_lab_time(
            pos,
            mom,
            time_step,
            laser_parameters,
            pulse_parameters,
            incidence_angle=incidence_angle,
        )
        dE, dB = compute_coherent_detector_fields_multifreq(
            new_pos,
            new_mom,
            initial_positions,
            detector_positions,
            freq_arr,
            is_lab_time=True,
            initial_momentum=initial_momenta,
        )
        next_state: IterationState = (
            new_pos,
            new_mom,
            acc_e + time_step * dE[:, 0, :],
            acc_b + time_step * dB[:, 0, :],
        )
        return next_state, None

    (_, _, det_e, det_b), _ = jax.lax.scan(
        scan_fn,
        (initial_positions, initial_momenta, det_e, det_b),
        None,
        length=num_time_steps,
    )
    return jax.lax.psum(det_e, "i"), jax.lax.psum(det_b, "i")


def _run_sharded_detector_simulation(
    initial_positions: jax.Array,
    initial_momenta: jax.Array,
    start_time: float,
    end_time: float,
    time_step: float,
    laser_parameters: LaguerreGaussBeamParameters,
    pulse_parameters: CosineSquaredPulseParameters,
    incidence_angle: float,
    central_frequency: float,
    detector_positions: jax.Array,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    num_det = len(detector_positions)
    det_e_total = jnp.zeros((num_det, 3), dtype=jnp.complex128)
    det_b_total = jnp.zeros((num_det, 3), dtype=jnp.complex128)

    for _, _, batch_pos, batch_mom in iterate_sharded_particle_batches(
        initial_positions, initial_momenta, batch_size
    ):
        batch_e, batch_b = _integrate_particles_coherent_detector(
            batch_pos,
            batch_mom,
            start_time,
            end_time,
            time_step,
            laser_parameters,
            pulse_parameters,
            incidence_angle,
            central_frequency,
            detector_positions,
        )
        det_e_total += batch_e.block_until_ready()
        det_b_total += batch_b.block_until_ready()

    return np.asarray(det_e_total), np.asarray(det_b_total)


def _parse_sweep_values(sweep: SweepKind, raw_values: str) -> list[Any]:
    if not raw_values.strip():
        defaults: dict[SweepKind, list[Any]] = {
            "gamma": [1.5, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0],
            "waist": [3.0, 5.0, 8.0, 12.0],
            "mode": [(0, 0), (0, 1), (0, 2), (1, 1)],
            "a0": [0.02, 0.1, 0.3, 0.6, 1.0],
            "distance": [2.0, 5.0, 12.0, 25.0],
            "bunch-radius": [0.6, 1.0, 1.5, 2.5],
            "thickness": [0.0, 0.2, 0.5, 1.0],
            "placement": [0.0],
        }
        return defaults[sweep]

    tokens = [tok.strip() for tok in raw_values.split(",") if tok.strip()]
    if sweep == "mode":
        modes: list[tuple[int, int]] = []
        for tok in tokens:
            sep = ":" if ":" in tok else "/"
            parts = tok.split(sep)
            if len(parts) != 2:
                raise ValueError(
                    f"Mode sweep values must be 'p:l' pairs (e.g. '0:0,0:1'), got '{tok}'"
                )
            modes.append((int(parts[0]), int(parts[1])))
        return modes
    return [float(tok) for tok in tokens]


def _compute_placement_nomogram_grid(
    *,
    laser_frequency: float,
    laser_wavelength: float,
    amplitude: float,
    polarization_name: str,
    radial_index: int,
    azimuthal_index: int,
    incidence_angle: float,
    bunch_radius_waists: float,
    containment_fraction: float,
    min_rayleighs: float,
    pulse_periods: float,
    exact_paraxial: bool,
) -> dict[str, np.ndarray]:
    gammas = np.array([1.5, 2.0, 3.0, 5.0, 10.0, 20.0], dtype=np.float64)
    w0_lambdas = np.array([2.0, 3.0, 5.0, 10.0, 20.0, 40.0], dtype=np.float64)
    dist_m = np.zeros((len(gammas), len(w0_lambdas)), dtype=np.float64)
    ap_mm = np.zeros((len(gammas), len(w0_lambdas)), dtype=np.float64)

    polarization, _ = get_polarization_by_name(polarization_name)
    laser_period = (2.0 * pi) / laser_frequency
    tau_0 = pulse_periods * laser_period
    pulse = CosineSquaredPulseParameters(phi_0=tau_0, tau_0=tau_0)

    for i, g_val in enumerate(gammas):
        for j, w_lam in enumerate(w0_lambdas):
            w_0 = float(w_lam) * laser_wavelength
            laser = LaguerreGaussBeamParameters(
                frequency=laser_frequency,
                wavelength=laser_wavelength,
                amplitude=amplitude,
                polarization=polarization,
                waist_radius=w_0,
                radial_index=radial_index,
                azimuthal_index=azimuthal_index,
                exact_paraxial=exact_paraxial,
            )
            rec = recommend_detector_placement(
                laser,
                float(g_val),
                bunch_radius_waists * w_0,
                pulse_parameters=pulse,
                incidence_angle=incidence_angle,
                containment_fraction=containment_fraction,
                min_rayleighs=min_rayleighs,
            )
            dist_m[i, j] = rec.distance_m
            ap_mm[i, j] = rec.aperture_radius_mm

    return {
        "gamma_values": gammas,
        "w0_lambda_values": w0_lambdas,
        "distance_m_grid": dist_m,
        "aperture_mm_grid": ap_mm,
    }


def _generate_scaling_plots(
    run_dir: Path,
    output_dir: Path | None,
    style: PlotStyle,
) -> list[Path]:
    target_dir = run_dir if output_dir is None else output_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    config = load_json(run_dir / "configuration.json")
    sweep: SweepKind = config["sweep"]
    generated: list[Path] = []

    nomogram_path = run_dir / "nomogram_data.npz"
    if nomogram_path.is_file():
        nom = np.load(nomogram_path)
        fig = plt.figure(figsize=(11.5, 4.6))
        plot_detector_placement_nomogram(
            fig,
            nom["gamma_values"],
            nom["w0_lambda_values"],
            nom["distance_m_grid"],
            nom["aperture_mm_grid"],
            title=(
                f"Detector Placement Nomogram (LG({config['radial_index']},{config['azimuthal_index']}), "
                f"$\\eta={config['containment_fraction'] * 100:.0f}\\%$)"
            ),
            style=style,
        )
        stem = target_dir / "placement_nomogram"
        save_figure(fig, stem, style.formats)
        generated.extend(Path(f"{stem}.{ext}") for ext in style.formats)

    results_path = run_dir / "scaling_results.json"
    if results_path.is_file():
        summary = load_json(results_path)
        records = summary.get("records", [])
        if records:
            x_vals = np.array([float(r["sweep_x"]) for r in records], dtype=np.float64)
            x_labels: dict[SweepKind, str] = {
                "gamma": "Lorentz factor $\\gamma$",
                "waist": "Laser waist $w_0 / \\lambda_0$",
                "mode": "Effective mode order $2p + |\\ell| + 1$",
                "a0": "Laser amplitude $a_0$",
                "distance": "Detector distance $R_{\\det} / z_{R,1}$",
                "bunch-radius": "Normalized bunch radius $R_b / w_0$",
                "thickness": "Normalized bunch thickness $L_z / \\lambda_1$",
                "placement": "Index",
            }
            sim_series = {
                "D4$\\sigma$": np.array([r["theta_d4sigma_sim_mrad"] for r in records]),
                "$\\theta_{50}$": np.array([r["theta_50_sim_mrad"] for r in records]),
                "$\\theta_{90}$": np.array([r["theta_90_sim_mrad"] for r in records]),
            }
            paraxial_series = {
                "D4$\\sigma$": np.array(
                    [r["theta_d4sigma_paraxial_mrad"] for r in records]
                ),
                "$\\theta_{50}$": np.array(
                    [r["theta_50_paraxial_mrad"] for r in records]
                ),
                "$\\theta_{90}$": np.array(
                    [r["theta_90_paraxial_mrad"] for r in records]
                ),
            }
            hankel_series = {
                "D4$\\sigma$": np.array(
                    [r["theta_d4sigma_hankel_mrad"] for r in records]
                ),
                "$\\theta_{50}$": np.array(
                    [r["theta_50_hankel_mrad"] for r in records]
                ),
                "$\\theta_{90}$": np.array(
                    [r["theta_90_hankel_mrad"] for r in records]
                ),
            }

            fit_annotation: str | None = None
            fit_info = summary.get("power_law_fit")
            if isinstance(fit_info, dict):
                exps = ", ".join(
                    f"{k}:{v:.2f}"
                    for k, v in fit_info.get("exponents", {}).items()
                    if abs(float(v)) > 1e-4
                )
                fit_annotation = f"Power-law fit ($\\theta_{{90}}$): {exps} ($R^2={fit_info['r_squared']:.4f}$)"
            elif isinstance(summary.get("a0_fit"), dict):
                af = summary["a0_fit"]
                scope_lbl = af.get("fit_scope", "all")
                fit_annotation = (
                    f"Nonlinear fit ($\\theta_{{90}}$, {scope_lbl}): "
                    f"$1 + {af['c_a']:.3f} a_0^2$ ($R^2={af['r_squared']:.4f}$)"
                )

            use_log_x = sweep in ("gamma", "waist", "mode")
            use_log_y = sweep in ("gamma", "waist", "mode")
            fig = plt.figure(figsize=(8.0, 5.2))
            plot_radiation_scaling_sweep(
                fig,
                x_vals,
                sim_series,
                paraxial_series=paraxial_series,
                hankel_series=hankel_series,
                x_label=x_labels[sweep],
                y_label="Cone half-angle [mrad]",
                title=f"Radiation Cone Scaling ({sweep} sweep)",
                log_x=use_log_x,
                log_y=use_log_y,
                fit_annotation=fit_annotation,
                style=style,
            )
            stem = target_dir / f"scaling_sweep_{sweep.replace('-', '_')}"
            save_figure(fig, stem, style.formats)
            generated.extend(Path(f"{stem}.{ext}") for ext in style.formats)

    profiles_path = run_dir / "radial_profiles.npz"
    if profiles_path.is_file() and results_path.is_file():
        prof = np.load(profiles_path)
        summary = load_json(results_path)
        records = summary.get("records", [])
        if records:
            rep_idx = (
                len(records) - 1 if sweep in ("bunch-radius", "a0", "thickness") else 0
            )
            label = records[rep_idx]["sweep_label"]
            fig = plt.figure(figsize=(11.5, 4.6))
            plot_cone_radial_cross_section(
                fig,
                prof[f"sim_angles_mrad_{rep_idx}"],
                prof[f"sim_intensity_{rep_idx}"],
                prof[f"sim_cdf_{rep_idx}"],
                paraxial_angles_mrad=prof[f"paraxial_angles_mrad_{rep_idx}"],
                paraxial_intensity=prof[f"paraxial_intensity_{rep_idx}"],
                paraxial_cdf=prof[f"paraxial_cdf_{rep_idx}"],
                hankel_angles_mrad=prof[f"hankel_angles_mrad_{rep_idx}"],
                hankel_intensity=prof[f"hankel_intensity_{rep_idx}"],
                hankel_cdf=prof[f"hankel_cdf_{rep_idx}"],
                title=f"Radial Cone Cross-Section ({label})",
                style=style,
            )
            stem = target_dir / "cone_radial_cross_section"
            save_figure(fig, stem, style.formats)
            generated.extend(Path(f"{stem}.{ext}") for ext in style.formats)

    return generated


def main(
    sweep: Annotated[
        SweepKind,
        typer.Option(
            help="Parameter to sweep: gamma, waist, mode, a0, distance, bunch-radius, thickness, or placement"
        ),
    ] = "gamma",
    values: Annotated[
        str,
        typer.Option(
            help="Optional comma-separated sweep values (for 'mode', use 'p:l' pairs like '0:0,0:1,1:1')"
        ),
    ] = "",
    gamma: Annotated[
        float, typer.Option(help="Baseline relativistic Lorentz factor gamma")
    ] = 2.0,
    a0: Annotated[
        float, typer.Option(help="Baseline normalized laser amplitude a_0")
    ] = 0.05,
    waist_lambda: Annotated[
        float, typer.Option(help="Baseline laser waist w_0 in units of lambda_0")
    ] = 5.0,
    radial_index: Annotated[int, typer.Option(help="Baseline LG radial index p")] = 0,
    azimuthal_index: Annotated[
        int, typer.Option(help="Baseline LG azimuthal index l")
    ] = 1,
    polarization_mode: Annotated[
        str,
        typer.Option(
            help="Laser polarization: linear-x, linear-y, right-circular, left-circular"
        ),
    ] = "linear-x",
    incidence_angle_deg: Annotated[
        float, typer.Option(help="Laser incidence angle in degrees")
    ] = 0.0,
    pulse_periods: Annotated[
        float, typer.Option(help="Cosine-squared pulse duration parameter tau_0 in T_0")
    ] = 6.0,
    bunch_radius_waists: Annotated[
        float, typer.Option(help="Electron sheet radius R_b in units of w_0")
    ] = 2.5,
    bunch_thickness_lambda1: Annotated[
        float,
        typer.Option(help="Bunch longitudinal thickness L_z in units of lambda_1"),
    ] = 0.0,
    num_electrons: Annotated[
        int, typer.Option(help="Number of macro-electrons per sweep simulation")
    ] = 512,
    batch_size: Annotated[
        int,
        typer.Option(
            help="Particle batch size (divides num_electrons and num_devices)"
        ),
    ] = 512,
    steps_per_period: Annotated[
        int, typer.Option(help="Number of RK4 time steps per laser period T_0")
    ] = 100,
    sampling_method: Annotated[
        Literal["polar-grid", "fibonacci", "random"],
        typer.Option(help="Thin-sheet particle sampling method"),
    ] = "polar-grid",
    detector_shape: Annotated[
        DetectorShape,
        typer.Option(help="Detector geometry: 'disk' or 'rect'"),
    ] = "disk",
    detector_distance_rayleighs: Annotated[
        float,
        typer.Option(help="Baseline far-field detector distance in units of z_R1"),
    ] = 12.0,
    containment_fraction: Annotated[
        float,
        typer.Option(help="Target encircled-energy fraction eta for aperture sizing"),
    ] = 0.99,
    detector_num_radial: Annotated[
        int, typer.Option(help="Number of radial quadrature rings for 'disk' detector")
    ] = 32,
    detector_num_azimuthal: Annotated[
        int, typer.Option(help="Number of azimuthal points for 'disk' detector")
    ] = 48,
    detector_grid_size: Annotated[
        int, typer.Option(help="Grid resolution per axis for 'rect' detector")
    ] = 48,
    detector_radial_sampling: Annotated[
        RadialSampling,
        typer.Option(help="Radial quadrature scheme for 'disk' detector"),
    ] = "gauss-legendre",
    fixed_distance_m: Annotated[
        float | None,
        typer.Option(help="Optional fixed physical detector distance in meters"),
    ] = None,
    exact_paraxial: Annotated[
        bool, typer.Option(help="Use exact paraxial longitudinal fields (E_z, B_z)")
    ] = True,
    seed: Annotated[int, typer.Option(help="Random number generator seed")] = 42,
    run_tag: Annotated[
        str, typer.Option(help="Optional custom tag for runs/radiation_scaling/<tag>")
    ] = "",
    overwrite: Annotated[
        bool, typer.Option(help="Overwrite latest run directory for this sweep")
    ] = False,
    plot_only: Annotated[
        bool,
        typer.Option(
            "--plot-only",
            rich_help_panel="Plotting",
            help="Skip simulation and regenerate plots from an existing run directory",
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
            help="Optional output directory for generated plots",
        ),
    ] = None,
    plot_titles: Annotated[
        bool,
        typer.Option("--plot-titles/--no-plot-titles", rich_help_panel="Plotting"),
    ] = True,
    plot_axis_labels: Annotated[
        bool,
        typer.Option(
            "--plot-axis-labels/--no-plot-axis-labels", rich_help_panel="Plotting"
        ),
    ] = True,
    plot_colorbar: Annotated[
        bool,
        typer.Option("--plot-colorbar/--no-plot-colorbar", rich_help_panel="Plotting"),
    ] = True,
    plot_grid: Annotated[
        bool,
        typer.Option("--plot-grid/--no-plot-grid", rich_help_panel="Plotting"),
    ] = True,
    plot_legend: Annotated[
        bool,
        typer.Option("--plot-legend/--no-plot-legend", rich_help_panel="Plotting"),
    ] = True,
    plot_ticks: Annotated[
        bool,
        typer.Option("--plot-ticks/--no-plot-ticks", rich_help_panel="Plotting"),
    ] = True,
    plot_formats: Annotated[
        str,
        typer.Option(rich_help_panel="Plotting", help="Comma-separated output formats"),
    ] = "pdf",
) -> None:
    """Analytical and numerical radiation cone scaling study & detector placement tool."""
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
            "radiation_scaling",
            run_dir=run_dir,
            overwrite=overwrite,
            overwrite_run_tag=f"{sweep}_latest",
            run_tag=run_tag,
        )
        generated = _generate_scaling_plots(
            target_run_dir, output_dir=plot_output_dir, style=plot_style
        )
        dest = target_run_dir if plot_output_dir is None else plot_output_dir
        print(
            f"[bold green]Generated {len(generated)} plot(s) from {target_run_dir} in {dest}[/bold green]"
        )
        return

    run_datetime = datetime.now(UTC).astimezone()
    laser_frequency = DEFAULT_LASER_FREQUENCY
    laser_wavelength = (2.0 * pi * c) / laser_frequency
    laser_period = (2.0 * pi) / laser_frequency
    incidence_angle = radians(incidence_angle_deg)
    polarization, _ = get_polarization_by_name(polarization_mode)

    output_directory = prepare_output_directory(
        "radiation_scaling",
        run_datetime,
        overwrite=overwrite,
        overwrite_run_tag=f"{sweep}_latest",
        run_tag=run_tag,
    )

    configuration: dict[str, Any] = {
        "sweep": sweep,
        "values": values,
        "gamma": gamma,
        "a_0": a0,
        "waist_lambda": waist_lambda,
        "radial_index": radial_index,
        "azimuthal_index": azimuthal_index,
        "polarization_mode": polarization_mode,
        "incidence_angle_deg": incidence_angle_deg,
        "pulse_periods": pulse_periods,
        "bunch_radius_waists": bunch_radius_waists,
        "bunch_thickness_lambda1": bunch_thickness_lambda1,
        "num_electrons": num_electrons,
        "batch_size": batch_size,
        "steps_per_period": steps_per_period,
        "sampling_method": sampling_method,
        "detector_shape": detector_shape,
        "detector_distance_rayleighs": detector_distance_rayleighs,
        "containment_fraction": containment_fraction,
        "fixed_distance_m": fixed_distance_m,
    }
    save_json(output_directory / "configuration.json", configuration)

    baseline_w0 = waist_lambda * laser_wavelength
    baseline_amp = a0 * m_e * c * laser_frequency / abs(q)
    nomogram = _compute_placement_nomogram_grid(
        laser_frequency=laser_frequency,
        laser_wavelength=laser_wavelength,
        amplitude=baseline_amp,
        polarization_name=polarization_mode,
        radial_index=radial_index,
        azimuthal_index=azimuthal_index,
        incidence_angle=incidence_angle,
        bunch_radius_waists=bunch_radius_waists,
        containment_fraction=containment_fraction,
        min_rayleighs=detector_distance_rayleighs,
        pulse_periods=pulse_periods,
        exact_paraxial=exact_paraxial,
    )
    np.savez(output_directory / "nomogram_data.npz", allow_pickle=True, **nomogram)

    if sweep == "placement":
        baseline_laser = LaguerreGaussBeamParameters(
            frequency=laser_frequency,
            wavelength=laser_wavelength,
            amplitude=baseline_amp,
            polarization=polarization,
            waist_radius=baseline_w0,
            radial_index=radial_index,
            azimuthal_index=azimuthal_index,
            exact_paraxial=exact_paraxial,
        )
        baseline_tau0 = pulse_periods * laser_period
        baseline_pulse = CosineSquaredPulseParameters(
            phi_0=baseline_tau0, tau_0=baseline_tau0
        )
        base_paraxial = compute_paraxial_scaling(
            baseline_laser, gamma, incidence_angle=incidence_angle
        )
        rec = recommend_detector_placement(
            baseline_laser,
            gamma,
            bunch_radius=bunch_radius_waists * baseline_w0,
            pulse_parameters=baseline_pulse,
            incidence_angle=incidence_angle,
            bunch_thickness=bunch_thickness_lambda1 * base_paraxial.wavelength_1,
            containment_fraction=containment_fraction,
            min_rayleighs=detector_distance_rayleighs,
            fixed_distance_m=fixed_distance_m,
            detector_shape=detector_shape,
            radial_sampling=detector_radial_sampling,
        )
        validity = check_regime_validity(
            rec.paraxial,
            pulse_parameters=baseline_pulse,
            bunch_radius=bunch_radius_waists * baseline_w0,
            bunch_thickness=bunch_thickness_lambda1 * base_paraxial.wavelength_1,
            num_electrons=num_electrons,
            steps_per_period=steps_per_period,
            detector_distance=rec.distance_au,
            min_rayleighs=detector_distance_rayleighs,
        )
        print(format_detector_placement_report(rec))
        if validity.has_warnings:
            print(f"[bold yellow]{format_regime_warnings(validity)}[/bold yellow]")
        placement_payload = rec.to_summary_dict()
        placement_payload["regime_validity"] = validity.to_summary_dict()
        save_json(output_directory / "placement_summary.json", placement_payload)
        generated = _generate_scaling_plots(
            output_directory, output_dir=plot_output_dir, style=plot_style
        )
        print(
            f"[bold green]Saved placement report and {len(generated)} plot(s) to {output_directory}[/bold green]"
        )
        return

    initialize_jax()
    num_devices = len(jax.devices())
    if num_electrons % batch_size != 0:
        raise ValueError(
            f"num_electrons ({num_electrons}) must be divisible by batch_size ({batch_size})"
        )
    if batch_size % num_devices != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by number of JAX devices ({num_devices})"
        )

    sweep_items = _parse_sweep_values(sweep, values)
    records: list[dict[str, Any]] = []
    profile_arrays: dict[str, np.ndarray] = {}

    for idx, val in enumerate(sweep_items):
        cur_gamma = float(val) if sweep == "gamma" else gamma
        cur_w_lam = float(val) if sweep == "waist" else waist_lambda
        cur_p, cur_l = val if sweep == "mode" else (radial_index, azimuthal_index)
        cur_a0 = float(val) if sweep == "a0" else a0
        cur_dist_zr = float(val) if sweep == "distance" else detector_distance_rayleighs
        cur_rb_w0 = float(val) if sweep == "bunch-radius" else bunch_radius_waists
        cur_lz_lam1 = float(val) if sweep == "thickness" else bunch_thickness_lambda1

        cur_w0 = cur_w_lam * laser_wavelength
        cur_amp = cur_a0 * m_e * c * laser_frequency / abs(q)
        cur_rb = cur_rb_w0 * cur_w0

        laser_params = LaguerreGaussBeamParameters(
            frequency=laser_frequency,
            wavelength=laser_wavelength,
            amplitude=cur_amp,
            polarization=polarization,
            waist_radius=cur_w0,
            radial_index=cur_p,
            azimuthal_index=cur_l,
            exact_paraxial=exact_paraxial,
        )
        paraxial = compute_paraxial_scaling(
            laser_params, cur_gamma, incidence_angle=incidence_angle
        )
        cur_lz = cur_lz_lam1 * paraxial.wavelength_1

        tau_0 = pulse_periods * laser_period
        t_coll = (
            tau_0 + (cur_rb * abs(sin(incidence_angle))) / c + 1.5 * laser_period
        ) / (1.0 + paraxial.beta * cos(incidence_angle))
        pulse_params = CosineSquaredPulseParameters(phi_0=t_coll, tau_0=tau_0)

        hankel = compute_hankel_diffraction(
            laser_params,
            cur_gamma,
            cur_rb,
            pulse_parameters=pulse_params,
            incidence_angle=incidence_angle,
            bunch_thickness=cur_lz,
            num_electrons_for_thickness=num_electrons,
        )

        # Keep distance exact to cur_dist_zr * z_R1 during distance sweeps
        rec_dist_m = (
            (cur_dist_zr * paraxial.rayleigh_range_1) * au_length_to_meters(1.0)
            if sweep == "distance"
            else fixed_distance_m
        )
        rec = recommend_detector_placement(
            laser_params,
            cur_gamma,
            cur_rb,
            pulse_parameters=pulse_params,
            incidence_angle=incidence_angle,
            bunch_thickness=cur_lz,
            containment_fraction=containment_fraction,
            min_rayleighs=cur_dist_zr,
            fixed_distance_m=rec_dist_m,
            detector_shape=detector_shape,
            radial_sampling=detector_radial_sampling,
        )
        validity = check_regime_validity(
            paraxial,
            pulse_parameters=pulse_params,
            bunch_radius=cur_rb,
            bunch_thickness=cur_lz,
            num_electrons=num_electrons,
            steps_per_period=steps_per_period,
            detector_distance=rec.distance_au,
            min_rayleighs=cur_dist_zr,
        )

        det_params = create_detector_parameters(
            detector_shape,
            span=2.0 * rec.aperture_radius_au,
            grid_size=detector_grid_size,
            num_radial=detector_num_radial,
            num_azimuthal=detector_num_azimuthal,
            radial_sampling=detector_radial_sampling,
        )
        grid: DetectorGrid = build_detector_grid(
            det_params,
            distance=rec.distance_au,
            reflection_angle=paraxial.reflection_angle,
            direction=-1,
        )

        generator = np.random.default_rng(seed + idx)
        pos_3d = generate_initial_positions_on_thin_sheet(
            disk_radius=cur_rb,
            num_particles=num_electrons,
            z_center=paraxial.beta * c * t_coll,
            thickness=cur_lz,
            sampling_method=sampling_method,
            generator=generator,
        )
        init_pos = jnp.asarray(to_position_four_vectors(pos_3d))
        init_mom = jnp.asarray(
            generate_initial_particle_momenta_moving_towards_laser(
                num_particles=num_electrons, gamma=cur_gamma, particle_mass=m_e
            )
        )

        time_step = laser_period / steps_per_period
        start_wall = perf_counter()
        det_e_lab, det_b_lab = _run_sharded_detector_simulation(
            init_pos,
            init_mom,
            0.0,
            2.0 * t_coll,
            time_step,
            laser_params,
            pulse_params,
            incidence_angle,
            paraxial.omega_1,
            jnp.asarray(grid.lab_positions_flat),
            batch_size,
        )
        elapsed = perf_counter() - start_wall

        det_e_local, det_b_local = project_fields_to_detector_frame(
            det_e_lab, det_b_lab, reflection_angle=paraxial.reflection_angle
        )
        cone = measure_radiation_cone(
            grid,
            det_e_local,
            paraxial.omega_1,
            magnetic_field=det_b_local,
            radial_index=cur_p,
            azimuthal_index=cur_l,
        )

        if sweep == "mode":
            sweep_x = float(2 * cur_p + abs(cur_l) + 1)
            sweep_label = f"LG({cur_p},{cur_l})"
        else:
            sweep_x = float(val)
            sweep_label = f"{sweep}={val}"

        row = {
            "sweep_index": idx,
            "sweep_x": sweep_x,
            "sweep_label": sweep_label,
            "gamma": cur_gamma,
            "w0_lambda": cur_w_lam,
            "p": cur_p,
            "l": cur_l,
            "mode_factor": sqrt(2 * cur_p + abs(cur_l) + 1),
            "a_0": cur_a0,
            "a_rms": paraxial.a_rms,
            "doppler_factor": paraxial.doppler_factor,
            "detector_distance_rayleighs": rec.distance_rayleighs,
            "detector_distance_m": rec.distance_m,
            "aperture_radius_mm": rec.aperture_radius_mm,
            "bunch_radius_w0": cur_rb_w0,
            "bunch_thickness_lambda1": cur_lz_lam1,
            "theta_d4sigma_sim_mrad": cone.theta_d4sigma * 1e3,
            "theta_d4sigma_paraxial_mrad": paraxial.theta_d4sigma * 1e3,
            "theta_d4sigma_hankel_mrad": hankel.theta_d4sigma * 1e3,
            "theta_50_sim_mrad": cone.encircled_half_angles[0.5] * 1e3,
            "theta_50_paraxial_mrad": paraxial.encircled_half_angles[0.5] * 1e3,
            "theta_50_hankel_mrad": hankel.encircled_half_angles[0.5] * 1e3,
            "theta_865_sim_mrad": cone.encircled_half_angles[0.865] * 1e3,
            "theta_865_paraxial_mrad": paraxial.encircled_half_angles[0.865] * 1e3,
            "theta_865_hankel_mrad": hankel.encircled_half_angles[0.865] * 1e3,
            "theta_90_sim_mrad": cone.encircled_half_angles[0.9] * 1e3,
            "theta_90_paraxial_mrad": paraxial.encircled_half_angles[0.9] * 1e3,
            "theta_90_hankel_mrad": hankel.encircled_half_angles[0.9] * 1e3,
            "theta_95_sim_mrad": cone.encircled_half_angles[0.95] * 1e3,
            "theta_95_paraxial_mrad": paraxial.encircled_half_angles[0.95] * 1e3,
            "theta_95_hankel_mrad": hankel.encircled_half_angles[0.95] * 1e3,
            "theta_99_sim_mrad": cone.encircled_half_angles[0.99] * 1e3,
            "theta_99_paraxial_mrad": paraxial.encircled_half_angles[0.99] * 1e3,
            "theta_99_hankel_mrad": hankel.encircled_half_angles[0.99] * 1e3,
            "effective_waist_lambda": cone.effective_waist / laser_wavelength,
            "paraxial_waist_lambda": paraxial.beam_radius_at(rec.distance_au)
            / laser_wavelength,
            "ellipticity": cone.ellipticity,
            "chi_e": validity.chi_e,
            "rr_loss_fraction": validity.radiation_reaction_loss_fraction,
            "is_regime_valid": not validity.has_warnings,
            "regime_warning_codes": ",".join(validity.codes),
            "wall_seconds": elapsed,
        }
        records.append(row)

        print(
            f"[{idx + 1}/{len(sweep_items)}] {sweep_label}: "
            f"theta_90 sim={row['theta_90_sim_mrad']:.3f} mrad | "
            f"paraxial={row['theta_90_paraxial_mrad']:.3f} mrad | "
            f"Hankel={row['theta_90_hankel_mrad']:.3f} mrad ({elapsed:.2f}s)"
        )
        for warn in validity.warnings:
            print(
                f"  [bold yellow][{warn.severity.upper()}:{warn.code}][/bold yellow] {warn.message}"
            )

        # Store radial cross-sections for offline plotting
        r_parax = np.linspace(0.0, rec.aperture_radius_au, 256, dtype=np.float64)
        w1_det = paraxial.beam_radius_at(rec.distance_au)
        u_parax = compute_lg_radial_envelope(
            r_parax, w1_det, p=cur_p, l=cur_l, is_lg=True
        )
        cdf_parax = compute_lg_encircled_energy_cdf(
            2.0 * np.square(r_parax / w1_det), p=cur_p, l=cur_l
        )

        profile_arrays[f"sim_angles_mrad_{idx}"] = cone.radial_profile_angles * 1e3
        profile_arrays[f"sim_intensity_{idx}"] = cone.radial_profile_intensity
        profile_arrays[f"sim_cdf_{idx}"] = cone.radial_profile_cdf
        profile_arrays[f"paraxial_angles_mrad_{idx}"] = (
            np.arctan(r_parax / rec.distance_au) * 1e3
        )
        profile_arrays[f"paraxial_intensity_{idx}"] = np.square(u_parax)
        profile_arrays[f"paraxial_cdf_{idx}"] = np.asarray(cdf_parax, dtype=np.float64)
        profile_arrays[f"hankel_angles_mrad_{idx}"] = hankel.angles_rad * 1e3
        profile_arrays[f"hankel_intensity_{idx}"] = hankel.intensity
        profile_arrays[f"hankel_cdf_{idx}"] = hankel.encircled_energy_cdf

    summary_payload: dict[str, Any] = {"sweep": sweep, "records": records}
    if sweep in ("gamma", "waist", "mode") and len(records) >= 2:
        fit = fit_cone_scaling_power_law(
            records,
            target_key="theta_90_sim_mrad",
            feature_keys=("gamma", "w0_lambda", "mode_factor"),
        )
        summary_payload["power_law_fit"] = asdict(fit)
        print(
            f"Power-law fit (theta_90): exponents={fit.exponents}, R^2={fit.r_squared:.5f}"
        )
    elif sweep == "a0" and len(records) >= 2:
        pert_records = [
            r for r in records if r["a_0"] <= 1.5 and r["doppler_factor"] > 1.0
        ]
        if len(pert_records) >= 2:
            fit_rows = pert_records
            fit_scope = "perturbative a0<=1.5"
        else:
            fit_rows = records
            fit_scope = "all (non-perturbative)"
            print(
                "[bold yellow][WARNING:a0_fit] Fewer than 2 perturbative points (a0 <= 1.5, D > 1); "
                "quadratic 1 + c_a * a0^2 fit across saturated/non-paraxial points is unreliable.[/bold yellow]"
            )
        a0_vals = np.array([r["a_0"] for r in fit_rows], dtype=np.float64)
        th_vals = np.array([r["theta_90_sim_mrad"] for r in fit_rows], dtype=np.float64)
        th0, c_a, r2 = fit_nonlinear_a0_correction(a0_vals, th_vals)
        summary_payload["a0_fit"] = {
            "theta_0_mrad": th0,
            "c_a": c_a,
            "r_squared": r2,
            "fit_scope": fit_scope,
            "num_points": len(fit_rows),
        }
        print(
            f"Nonlinear a_0 fit (theta_90, {fit_scope}): theta_0={th0:.3f} mrad, c_a={c_a:.4f}, R^2={r2:.5f}"
        )

    save_json(output_directory / "scaling_results.json", summary_payload)
    np.savez(
        output_directory / "radial_profiles.npz", allow_pickle=True, **profile_arrays
    )
    if records:
        with open(
            output_directory / "scaling_results.csv", "w", newline=""
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    generated = _generate_scaling_plots(
        output_directory, output_dir=plot_output_dir, style=plot_style
    )
    print(
        f"[bold green]Completed {sweep} scaling study ({len(generated)} plots saved) in {output_directory}[/bold green]"
    )


if __name__ == "__main__":
    typer.run(main)
