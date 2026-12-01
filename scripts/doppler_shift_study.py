from datetime import UTC, datetime
from math import pi
from pathlib import Path
from time import perf_counter
from typing import Annotated

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np
import typer
from rich import print

from electrodynamics.beams import LaguerreGaussBeamParameters
from electrodynamics.constants import (
    DEFAULT_LASER_FREQUENCY,
    ELECTRON_CHARGE,
    ELECTRON_MASS,
    SPEED_OF_LIGHT,
)
from electrodynamics.fields import (
    compute_doppler_shift_factor,
    compute_scattered_electric_and_magnetic_fields,
)
from electrodynamics.initial_conditions import (
    generate_initial_particle_momenta_moving_towards_laser,
    generate_initial_positions_uniformly_on_disk,
    to_position_four_vectors,
)
from electrodynamics.integrate import integration_step_rk4
from electrodynamics.jax import initialize_jax, iterate_sharded_particle_batches
from electrodynamics.plotting import build_plot_style
from electrodynamics.polarization import Polarizations
from electrodynamics.pulse import PulseWithFlatPeakParameters
from electrodynamics.run_plots import plot_doppler_shift_run
from electrodynamics.serialization import (
    prepare_output_directory,
    resolve_existing_run_directory,
    save_json,
)

type PulseParameters = PulseWithFlatPeakParameters


@jdc.pytree_dataclass
class IntegrationResult:
    frequencies: np.ndarray

    scattered_electric_field_spectrum: jax.Array
    scattered_magnetic_field_spectrum: jax.Array


type IterationState = tuple[float, jax.Array, jax.Array, jax.Array, jax.Array]


@jax.shard_map(
    in_specs=(jax.P("i"),) * 2 + (None,) * 9,
    out_specs=(jax.P("i"),) * 2,
)
def integrate_particles(
    initial_positions: jax.Array,
    initial_momenta: jax.Array,
    start_time: jdc.Static[float],
    end_time: jdc.Static[float],
    time_step: jdc.Static[float],
    laser_parameters: jdc.Static[LaguerreGaussBeamParameters],
    pulse_parameters: jdc.Static[PulseParameters],
    central_frequency: jdc.Static[float],
    frequency_width: jdc.Static[float],
    num_frequencies: jdc.Static[int],
    spectrum_measurement_position: jdc.Static[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Compute the trajectory and the scattered radiation from particles
    under the action of the laser pulse.
    """
    frequencies = jnp.linspace(
        central_frequency - frequency_width / 2,
        central_frequency + frequency_width / 2,
        num_frequencies,
    )

    batch_size = len(initial_positions)

    scattered_electric_field = jax.lax.pcast(
        jnp.zeros(shape=(batch_size, num_frequencies, 3), dtype=jnp.complex128),
        "i",
        to="varying",
    )
    scattered_magnetic_field = jax.lax.pcast(
        jnp.zeros(shape=(batch_size, num_frequencies, 3), dtype=jnp.complex128),
        "i",
        to="varying",
    )

    compute_scattered_fields_for_all_frequencies = jax.vmap(
        compute_scattered_electric_and_magnetic_fields,
        in_axes=(0, None, None, None, None),
        out_axes=1,
    )

    num_time_steps = int((end_time - start_time) / time_step) + 1

    def scan_fn(u: IterationState, _: None) -> tuple[IterationState, None]:
        (
            proper_time,
            previous_positions,
            previous_momenta,
            previous_scattered_electric_field,
            previous_scattered_magnetic_field,
        ) = u

        new_positions, new_momenta = integration_step_rk4(
            previous_positions,
            previous_momenta,
            time_step,
            laser_parameters,
            pulse_parameters,
        )

        electric_field, magnetic_field = compute_scattered_fields_for_all_frequencies(
            frequencies,
            new_positions,
            new_momenta,
            initial_positions,
            spectrum_measurement_position,
        )
        new_scattered_electric_field = (
            previous_scattered_electric_field + time_step * electric_field
        )
        new_scattered_magnetic_field = (
            previous_scattered_magnetic_field + time_step * magnetic_field
        )

        u_next = (
            proper_time + time_step,
            new_positions,
            new_momenta,
            new_scattered_electric_field,
            new_scattered_magnetic_field,
        )
        return u_next, None

    (
        (
            _final_time,
            _final_positions,
            _final_momenta,
            scattered_electric_field,
            scattered_magnetic_field,
        ),
        _,
    ) = jax.lax.scan(
        scan_fn,
        (
            start_time,
            initial_positions,
            initial_momenta,
            scattered_electric_field,
            scattered_magnetic_field,
        ),
        None,
        length=num_time_steps,
    )

    return scattered_electric_field, scattered_magnetic_field


def simulate_trajectories(
    initial_positions: jax.Array,
    initial_momenta: jax.Array,
    start_time: jdc.Static[float],
    end_time: jdc.Static[float],
    time_step: jdc.Static[float],
    laser_parameters: jdc.Static[LaguerreGaussBeamParameters],
    pulse_parameters: jdc.Static[PulseParameters],
    central_frequency: jdc.Static[float],
    frequency_width: jdc.Static[float],
    num_frequencies: jdc.Static[int],
    spectrum_measurement_position: jax.Array,
    batch_size: jdc.Static[int] = 1024,
) -> IntegrationResult:
    print(
        "Simulating trajectories for all particles and computing frequency spectrum of scattered field"
    )

    scattered_electric_field_spectrum = jnp.zeros(
        (num_frequencies, 3), dtype=jnp.complex128
    )
    scattered_magnetic_field_spectrum = jnp.zeros(
        (num_frequencies, 3), dtype=jnp.complex128
    )

    for (
        index,
        _num_batches,
        batch_positions,
        batch_momenta,
    ) in iterate_sharded_particle_batches(
        initial_positions, initial_momenta, batch_size
    ):
        print(f"Batch #{index}")
        (
            batch_scattered_electric_field_spectrum,
            batch_scattered_magnetic_field_spectrum,
        ) = integrate_particles(
            batch_positions,
            batch_momenta,
            start_time,
            end_time,
            time_step,
            laser_parameters,
            pulse_parameters,
            central_frequency,
            frequency_width,
            num_frequencies,
            spectrum_measurement_position,
        )

        scattered_electric_field_spectrum += jnp.sum(
            batch_scattered_electric_field_spectrum, axis=0
        ).block_until_ready()
        scattered_magnetic_field_spectrum += jnp.sum(
            batch_scattered_magnetic_field_spectrum, axis=0
        ).block_until_ready()

    return IntegrationResult(
        np.linspace(
            central_frequency - frequency_width / 2,
            central_frequency + frequency_width / 2,
            num_frequencies,
        ),
        scattered_electric_field_spectrum,
        scattered_magnetic_field_spectrum,
    )


def main(
    radial_index: Annotated[
        int, typer.Option(help="Integer counting radial nodes of the LG beam profile")
    ] = 2,
    azimuthal_index: Annotated[
        int,
        typer.Option(
            help="Integer controlling the on-axis phase singularity (topological charge)."
        ),
    ] = -2,
    a_0: Annotated[float, typer.Option(help="Normalized laser intensity")] = 1e-1,
    gamma: Annotated[float, typer.Option(help="Electrons' relativistic factor")] = 1,
    num_electrons: Annotated[
        int, typer.Option(help="Number of electrons to simulate")
    ] = 4096,
    batch_size: Annotated[
        int, typer.Option(help="Number of electrons to simulate in each batch")
    ] = 1024,
    frequency_window_percentage: Annotated[
        float,
        typer.Option(
            help="Percentage of the central Doppler-shifted frequency around which to measure the spectrum."
        ),
    ] = 0.2,
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Overwrite last run instead of creating a new directory, indexed with the timestamp of the current run."
        ),
    ] = False,
    exact_paraxial: Annotated[
        bool,
        typer.Option(
            help="Use exact paraxial derivatives for longitudinal EM fields (`E_z`, `B_z`) instead of envelope-only approximation."
        ),
    ] = True,
    run_tag: Annotated[
        str,
        typer.Option(help="Optional custom tag for the output directory under runs/"),
    ] = "",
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
    """Simulates a Laguerre-Gauss laser pulse hitting a bunch of electrons moving at relativistic speeds.
    The scattered radiation is Doppler-shifted to much higher frequencies.

    We measure the frequency spectrum of the scattered radiation at a fixed point on the detector.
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
            "doppler_shift",
            run_dir=run_dir,
            overwrite=overwrite,
            run_tag=run_tag,
        )
        generated = plot_doppler_shift_run(
            target_run_dir, output_dir=plot_output_dir, style=plot_style
        )
        destination = target_run_dir if plot_output_dir is None else plot_output_dir
        print(
            f"[bold green]Generated {len(generated)} plot(s) from {target_run_dir} in {destination}[/bold green]"
        )
        return

    run_datetime = datetime.now(UTC).astimezone()
    print(f"Started run at {run_datetime}")

    initialize_jax()

    c = SPEED_OF_LIGHT
    m_e = ELECTRON_MASS
    q = ELECTRON_CHARGE

    laser_frequency = DEFAULT_LASER_FREQUENCY
    laser_wavelength = (2 * pi * c) / laser_frequency

    amplitude = a_0 * m_e * c * laser_frequency / abs(q)
    polarization = Polarizations.RIGHT_CIRCULAR.value
    waist_radius = 75 * laser_wavelength

    laser_parameters = LaguerreGaussBeamParameters(
        laser_frequency,
        laser_wavelength,
        amplitude,
        polarization,
        waist_radius,
        radial_index,
        azimuthal_index,
        exact_paraxial,
    )

    seed = 42
    generator = np.random.default_rng(seed)
    disk_radius = 100 * laser_wavelength
    initial_positions_3d = generate_initial_positions_uniformly_on_disk(
        generator, disk_radius, num_electrons
    )
    initial_positions = to_position_four_vectors(initial_positions_3d)

    initial_momenta = generate_initial_particle_momenta_moving_towards_laser(
        num_particles=num_electrons, gamma=gamma, particle_mass=m_e
    )

    initial_positions = jnp.asarray(initial_positions)
    initial_momenta = jnp.asarray(initial_momenta)

    tau_0 = (10 * np.pi) / laser_frequency
    phi_0 = 5 * tau_0
    peak_duration_periods = 10

    pulse_parameters = PulseWithFlatPeakParameters(phi_0, tau_0, peak_duration_periods)

    integration_start_time = 0.0
    stretching_factor = gamma + np.sqrt(gamma**2 - 1)
    integration_end_time = (
        10 * tau_0 + peak_duration_periods * tau_0
    ) / stretching_factor
    time_step = ((2 * pi) / laser_frequency) / 100 / stretching_factor

    print(
        f"Integrating from t = {integration_start_time} to t = {integration_end_time}, with a time step of dt = {time_step}"
    )

    doppler_shift_factor = compute_doppler_shift_factor(gamma, m_e, q, a_0)
    central_frequency = laser_parameters.frequency * doppler_shift_factor
    print(f"Looking around Fourier frequency omega = {central_frequency}")

    frequency_width = frequency_window_percentage * central_frequency
    num_frequencies = 256

    z_distance = -25_000 * laser_wavelength
    spectrum_measurement_position = jnp.array(
        (
            15 * laser_wavelength,
            15 * laser_wavelength,
            z_distance,
        )
    )
    print(
        f"Measuring scattered radiation frequency spectrum at {spectrum_measurement_position}"
    )

    output_directory = prepare_output_directory(
        "doppler_shift", run_datetime, overwrite=overwrite, run_tag=run_tag
    )

    print("Saving run configuration")
    configuration = {
        "num_electrons": num_electrons,
        "a_0": a_0,
        "laser_parameters": laser_parameters,
        "pulse_parameters": pulse_parameters,
        "electrons_initial_gamma": gamma,
        "central_frequency_au": central_frequency,
        "time_start": integration_start_time,
        "time_end": integration_end_time,
        "time_end_in_multiples_of_tau_0": f"{integration_end_time / tau_0} * tau_0",
        "time_delta": time_step,
        "spectrum_measurement_position": spectrum_measurement_position,
        "spectrum_measurement_position_in_multiples_of_lambda": spectrum_measurement_position
        / laser_wavelength,
    }
    save_json(output_directory / "configuration.json", configuration)

    print("Starting simulation")
    start_time = perf_counter()

    result = simulate_trajectories(
        initial_positions,
        initial_momenta,
        integration_start_time,
        integration_end_time,
        time_step,
        laser_parameters,
        pulse_parameters,
        central_frequency,
        frequency_width,
        num_frequencies,
        spectrum_measurement_position,
        batch_size,
    )

    end_time = perf_counter()
    print(f"Took {end_time - start_time} seconds")

    np.save(output_directory / "spectrum_frequencies.npy", result.frequencies)
    np.save(
        output_directory / "spectrum_electric_field.npy",
        np.asarray(result.scattered_electric_field_spectrum),
    )

    print("Plotting scattered electric field spectrum")
    plot_doppler_shift_run(
        output_directory, output_dir=plot_output_dir, style=plot_style
    )


if __name__ == "__main__":
    typer.run(main)
