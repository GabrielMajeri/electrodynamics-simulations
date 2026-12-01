from dataclasses import dataclass
from math import pi
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from rich import print

from electrodynamics.angular_momentum import (
    compute_oam_tilt_angle_chen,
    compute_particle_angular_momentum_z,
    integrate_detector_oam_spectral_density,
)
from electrodynamics.constants import (
    DEFAULT_LASER_FREQUENCY,
    ELECTRON_CHARGE,
    ELECTRON_MASS,
    HARTREE_TO_EV,
    SPEED_OF_LIGHT,
)
from electrodynamics.detector import build_detector_grid
from electrodynamics.fields import (
    compute_doppler_shift_factor,
    compute_relativistic_reflection_parameters,
)
from electrodynamics.plotting import (
    PlotStyle,
    _resolve_style,
    infer_detector_area_weights,
    plot_angular_momentum_distribution,
    plot_detector_oam_density,
    plot_detector_radiation_and_oam,
    plot_detector_transverse_oam_density,
    plot_detector_vortex_phase,
    plot_experimental_setup,
    plot_field_multipliers,
    plot_final_momentum_distribution,
    plot_laser_pulse_envelope,
    plot_oam_noncollinearity_tilt_curves,
    plot_oam_noncollinearity_vector_diagram,
    plot_oscillatory_kernel,
    plot_oscillatory_kernel_exponents,
    plot_scattered_radiation_spectrum,
    plot_trajectory_momenta,
    plot_trajectory_positions,
    save_detector_field_component_plots,
    save_figure,
    save_nanofiber_final_plots,
    save_nanofiber_snapshot_plots,
)
from electrodynamics.serialization import (
    detector_parameters_from_config,
    load_json,
    save_json,
)


@dataclass(frozen=True)
class _SnapshotRecord:
    time: float
    positions: np.ndarray
    momenta: np.ndarray


def _resolve_out_dir(run_dir: Path, output_dir: Path | None) -> Path:
    out_dir = run_dir if output_dir is None else output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _all_formats_exist(stem: Path, formats: tuple[str, ...]) -> bool:
    return all(Path(f"{stem}.{ext}").is_file() for ext in formats)


def _gaussian_envelope_with_flat_peak_np(
    phi: np.ndarray, phi_0: float, tau_0: float, peak_duration_periods: int
) -> np.ndarray:
    s1 = (phi - phi_0) / tau_0
    s2 = (phi - peak_duration_periods * tau_0 - phi_0) / tau_0
    return np.where(
        phi < phi_0,
        np.exp(-np.square(s1)),
        np.where(
            phi < phi_0 + peak_duration_periods * tau_0, 1.0, np.exp(-np.square(s2))
        ),
    )


def _load_snapshots_npz(path: Path) -> list[Any]:
    with np.load(path) as data:
        times = np.asarray(data["times"])
        positions = np.asarray(data["positions"])
        momenta = np.asarray(data["momenta"])
    return [
        _SnapshotRecord(
            time=float(times[idx]),
            positions=positions[idx],
            momenta=momenta[idx],
        )
        for idx in range(len(times))
    ]


def plot_flying_mirror_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
) -> list[Path]:
    """Generates all flying-mirror reflection plots from a saved simulation run directory."""
    resolved_style = _resolve_style(style)
    out_dir = _resolve_out_dir(run_dir, output_dir)
    cfg = load_json(run_dir / "configuration.json")

    laser_cfg = cfg["laser_parameters"]
    laser_wavelength = float(laser_cfg["wavelength"])
    waist_radius = float(laser_cfg["waist_radius"])
    gamma = float(cfg["gamma"])
    incidence_angle_deg = float(cfg["incidence_angle_deg"])
    theta_re = float(cfg["theta_re_rad"])
    doppler_factor = float(cfg["doppler_factor"])
    reflected_frequency = float(cfg["reflected_frequency_au"])
    reflected_wavelength = laser_wavelength / doppler_factor
    reflected_wavelength_um = float(
        cfg.get("reflected_wavelength_um", 0.8 / doppler_factor)
    )
    reflected_wavelength_nm = 1000.0 * reflected_wavelength_um
    photon_energy_ev = reflected_frequency * HARTREE_TO_EV
    reflected_wavenumber = (2 * pi) / reflected_wavelength

    generated: list[Path] = []

    coords_path = run_dir / "detector_local_coords.npy"
    local_coords_2d = np.load(coords_path) if coords_path.exists() else None

    detector_parameters = (
        detector_parameters_from_config(cfg, local_coords_2d)
        if ("detector_parameters" in cfg or local_coords_2d is not None)
        else None
    )

    init_pos_path = run_dir / "initial_positions.npy"
    init_mom_path = run_dir / "initial_momenta.npy"
    final_pos_path = run_dir / "final_positions.npy"
    final_mom_path = run_dir / "final_momenta.npy"

    if (
        init_pos_path.exists()
        and init_mom_path.exists()
        and detector_parameters is not None
    ):
        init_pos = np.load(init_pos_path)
        init_mom = np.load(init_mom_path)
        if local_coords_2d is not None:
            detector_distance = abs(float(local_coords_2d[0, 0, 2]))
        else:
            dist_lambda = float(
                cfg.get(
                    "actual_detector_distance_lambda",
                    cfg.get("detector_distance_lambda", 5000.0),
                )
            )
            detector_distance = dist_lambda * laser_wavelength

        detector_grid = build_detector_grid(
            detector_parameters,
            distance=detector_distance,
            reflection_angle=theta_re,
            direction=-1,
        )
        fig = plt.figure(figsize=(8, 5), dpi=300)
        plot_experimental_setup(
            fig,
            init_pos,
            init_mom,
            detector_parameters,
            detector_grid.lab_positions_flat,
            style=resolved_style,
        )
        stem = out_dir / "experimental_setup"
        save_figure(fig, stem, formats=resolved_style.formats)
        generated.append(stem)
    else:
        print(
            "[yellow]Skipping experimental_setup plot (missing initial_positions.npy or initial_momenta.npy).[/yellow]"
        )

    if init_pos_path.exists() and final_mom_path.exists():
        init_pos = np.load(init_pos_path)
        final_mom = np.load(final_mom_path)
        init_pos_3d = init_pos[:, 1:4] if init_pos.shape[-1] == 4 else init_pos
        fig = plt.figure(dpi=200)
        plot_final_momentum_distribution(
            fig,
            init_pos_3d,
            waist_radius,
            final_mom[:, 3],
            style=resolved_style,
        )
        stem = out_dir / "final_momenta"
        save_figure(fig, stem, formats=resolved_style.formats)
        generated.append(stem)

    if init_pos_path.exists() and final_pos_path.exists() and final_mom_path.exists():
        init_pos = np.load(init_pos_path)
        final_pos = np.load(final_pos_path)
        final_mom = np.load(final_mom_path)
        init_pos_3d = init_pos[:, 1:4] if init_pos.shape[-1] == 4 else init_pos
        angular_momenta = compute_particle_angular_momentum_z(final_pos, final_mom)
        fig = plt.figure(dpi=200)
        plot_angular_momentum_distribution(
            fig,
            init_pos_3d,
            waist_radius,
            np.asarray(angular_momenta),
            style=resolved_style,
        )
        stem = out_dir / "final_angular_momenta"
        save_figure(fig, stem, formats=resolved_style.formats)
        generated.append(stem)

    spec_freq_path = run_dir / "spectrum_frequencies.npy"
    spec_E_path = run_dir / "spectrum_electric_field.npy"
    if spec_freq_path.exists() and spec_E_path.exists():
        frequencies = np.load(spec_freq_path)
        spec_E_np = np.load(spec_E_path)
        fig = plt.figure(dpi=200)
        plot_scattered_radiation_spectrum(
            fig,
            reflected_frequency,
            frequencies,
            spec_E_np,
            style=resolved_style,
        )
        stem = out_dir / "electric_field_spectrum"
        save_figure(fig, stem, formats=resolved_style.formats)
        generated.append(stem)

    det_E_path = run_dir / "detector_electric_field.npy"
    det_dLz_path = run_dir / "detector_dL_z.npy"
    weights_path = run_dir / "detector_area_weights.npy"

    area_weights = (
        np.load(weights_path)
        if weights_path.exists()
        else (
            infer_detector_area_weights(local_coords_2d, detector_parameters)
            if local_coords_2d is not None
            else None
        )
    )

    if local_coords_2d is not None and det_E_path.exists() and det_dLz_path.exists():
        det_E_local = np.load(det_E_path)
        dL_z = np.load(det_dLz_path)

        if photon_energy_ev >= 100.0:
            energy_label = f"\\hbar\\omega_1={photon_energy_ev / 1000.0:.2f}\\,\\mathrm{{keV}}, \\lambda_1={reflected_wavelength_nm:.2f}\\,\\mathrm{{nm}}"
        else:
            energy_label = f"\\lambda_1={reflected_wavelength_um:.3f}\\,\\mu\\mathrm{{m}}"

        fig = plt.figure(dpi=200)
        plot_detector_radiation_and_oam(
            fig,
            local_coords_2d,
            det_E_local,
            dL_z,
            laser_wavelength,
            title=(
                f"Flying Mirror Reflected Vortex Beam ($\\gamma={gamma:.2f}, \\theta_{{\\mathrm{{in}}}}={incidence_angle_deg:.0f}^\\circ \\to "
                f"{energy_label}$)"
            ),
            wave_number=reflected_wavenumber,
            area_weights=area_weights,
            detector_parameters=detector_parameters,
            style=resolved_style,
        )
        stem = out_dir / "detector_radiation_and_oam"
        save_figure(fig, stem, formats=resolved_style.formats)
        generated.append(stem)

        fig = plt.figure(figsize=(7, 6), dpi=200)
        plot_detector_oam_density(
            fig,
            local_coords_2d,
            dL_z,
            laser_wavelength,
            area_weights=area_weights,
            detector_parameters=detector_parameters,
            style=resolved_style,
        )
        oam_stem = out_dir / "detector_oam_density"
        save_figure(fig, oam_stem, formats=resolved_style.formats)
        generated.append(oam_stem)

        fig = plt.figure(figsize=(7, 6), dpi=200)
        plot_detector_vortex_phase(
            fig,
            local_coords_2d,
            det_E_local,
            laser_wavelength,
            wave_number=reflected_wavenumber,
            detector_parameters=detector_parameters,
            style=resolved_style,
        )
        phase_stem = out_dir / "detector_vortex_phase"
        save_figure(fig, phase_stem, formats=resolved_style.formats)
        generated.append(phase_stem)
    elif local_coords_2d is not None and det_dLz_path.exists():
        dL_z = np.load(det_dLz_path)
        fig = plt.figure(figsize=(7, 6), dpi=200)
        plot_detector_oam_density(
            fig,
            local_coords_2d,
            dL_z,
            laser_wavelength,
            area_weights=area_weights,
            detector_parameters=detector_parameters,
            style=resolved_style,
        )
        oam_stem = out_dir / "detector_oam_density"
        save_figure(fig, oam_stem, formats=resolved_style.formats)
        generated.append(oam_stem)
    elif local_coords_2d is not None and det_E_path.exists():
        det_E_local = np.load(det_E_path)
        fig = plt.figure(figsize=(7, 6), dpi=200)
        plot_detector_vortex_phase(
            fig,
            local_coords_2d,
            det_E_local,
            laser_wavelength,
            wave_number=reflected_wavenumber,
            detector_parameters=detector_parameters,
            style=resolved_style,
        )
        phase_stem = out_dir / "detector_vortex_phase"
        save_figure(fig, phase_stem, formats=resolved_style.formats)
        generated.append(phase_stem)

    if det_E_path.exists() and detector_parameters is not None:
        det_E_local = np.load(det_E_path)
        save_detector_field_component_plots(
            out_dir,
            det_E_local,
            detector_parameters,
            waist_radius,
            formats=resolved_style.formats,
            local_coords_2d=local_coords_2d,
            style=resolved_style,
        )
        for comp in ("x", "y", "z", "norm"):
            generated.append(out_dir / f"electric_field_{comp}")

    if not generated:
        raise FileNotFoundError(
            f"No plottable simulation data found in '{run_dir}'."
        )
    return generated


def plot_extended_oam_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
    save_summary: bool = True,
) -> dict[str, Any]:
    """Generates standalone non-collinearity geometry and OAM decomposition figures
    from a flying-mirror run directory, reusing existing detector plots where present.
    """
    resolved_style = _resolve_style(style)
    out_dir = _resolve_out_dir(run_dir, output_dir)
    cfg = load_json(run_dir / "configuration.json")

    gamma = float(cfg["gamma"])
    beta = float(cfg["beta"]) if "beta" in cfg else float(np.sqrt(1.0 - 1.0 / (gamma**2)))
    theta_in_deg = float(cfg["incidence_angle_deg"])
    theta_in = float(cfg["incidence_angle_rad"])

    _, theta_re, _, phi = compute_relativistic_reflection_parameters(gamma, theta_in)
    _, _, theta_tilt, p_re_chen, j_re_chen = compute_oam_tilt_angle_chen(
        gamma, theta_in
    )

    coords = np.load(run_dir / "detector_local_coords.npy")
    det_dL_z = np.load(run_dir / "detector_dL_z.npy")
    detector_parameters = detector_parameters_from_config(cfg, coords)

    laser_wavelength = float(cfg["laser_parameters"]["wavelength"])
    weights_path = run_dir / "detector_area_weights.npy"
    area_weights = (
        np.load(weights_path)
        if weights_path.exists()
        else infer_detector_area_weights(coords, detector_parameters)
    )
    total_Lz = integrate_detector_oam_spectral_density(
        coords, det_dL_z, area_weights=area_weights
    )

    # 1. Standalone vector configuration diagram
    fig = plt.figure(figsize=(7, 6), dpi=300)
    plot_oam_noncollinearity_vector_diagram(
        fig,
        beta=beta,
        gamma=gamma,
        theta_in_deg=theta_in_deg,
        theta_in=theta_in,
        theta_re=theta_re,
        phi=phi,
        theta_tilt=theta_tilt,
        style=resolved_style,
    )
    save_figure(
        fig, out_dir / "extended_oam_vector_configuration", formats=resolved_style.formats
    )

    # 2. Standalone parametric tilt curves
    fig = plt.figure(figsize=(7, 6), dpi=300)
    plot_oam_noncollinearity_tilt_curves(
        fig,
        beta=beta,
        gamma=gamma,
        theta_in_deg=theta_in_deg,
        phi=phi,
        theta_tilt=theta_tilt,
        style=resolved_style,
    )
    save_figure(
        fig, out_dir / "extended_oam_tilt_angles", formats=resolved_style.formats
    )

    # 3. Standalone transverse OAM density dL_x' (STOV mode)
    fig = plt.figure(figsize=(7, 6), dpi=300)
    plot_detector_transverse_oam_density(
        fig,
        coords,
        det_dL_z,
        theta_tilt=theta_tilt,
        laser_wavelength=laser_wavelength,
        detector_parameters=detector_parameters,
        style=resolved_style,
    )
    save_figure(
        fig,
        out_dir / "extended_oam_transverse_oam_density",
        formats=resolved_style.formats,
    )

    # 4. Longitudinal OAM density dL_z' — reuse existing detector_oam_density if present
    longitudinal_stem = out_dir / "detector_oam_density"
    if _all_formats_exist(longitudinal_stem, resolved_style.formats):
        print(
            f"[cyan]Reusing existing standalone longitudinal OAM density plot at '{longitudinal_stem}'.[/cyan]"
        )
    else:
        fig = plt.figure(figsize=(7, 6), dpi=200)
        plot_detector_oam_density(
            fig,
            coords,
            det_dL_z,
            laser_wavelength,
            area_weights=area_weights,
            detector_parameters=detector_parameters,
            style=resolved_style,
        )
        save_figure(fig, longitudinal_stem, formats=resolved_style.formats)

    summary_data: dict[str, Any] = {
        "beta": beta,
        "gamma": gamma,
        "incidence_angle_deg": theta_in_deg,
        "reflection_angle_deg": float(np.degrees(theta_re)),
        "pulse_front_tilt_angle_deg": float(np.degrees(phi)),
        "noncollinearity_angle_deg": float(np.degrees(theta_tilt)),
        "noncollinearity_angle_rad": float(theta_tilt),
        "P_re_normalized": p_re_chen.tolist(),
        "J_re_normalized": j_re_chen.tolist(),
        "longitudinal_OAM_fraction": float(np.dot(j_re_chen, p_re_chen)),
        "transverse_OAM_fraction": float(np.sin(theta_tilt)),
        "transverse_to_longitudinal_ratio": float(np.tan(theta_tilt)),
        "total_longitudinal_OAM_au": total_Lz,
    }
    if save_summary:
        save_json(out_dir / "extended_oam_diagnostics_summary.json", summary_data)
    return summary_data


def plot_oam_transfer_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
) -> list[Path]:
    """Generates OAM transfer study plots from a saved simulation run directory."""
    resolved_style = _resolve_style(style)
    out_dir = _resolve_out_dir(run_dir, output_dir)
    cfg = load_json(run_dir / "configuration.json")

    laser_cfg = cfg["laser_parameters"]
    laser_frequency = float(laser_cfg["frequency"])
    laser_wavelength = float(laser_cfg["wavelength"])
    waist_radius = float(laser_cfg["waist_radius"])
    gamma = float(cfg.get("electrons_initial_gamma", 1.0))

    if "central_frequency_au" in cfg:
        central_frequency = float(cfg["central_frequency_au"])
    else:
        a_0 = float(
            cfg.get(
                "a_0",
                float(laser_cfg["amplitude"])
                * abs(ELECTRON_CHARGE)
                / (ELECTRON_MASS * SPEED_OF_LIGHT * laser_frequency),
            )
        )
        central_frequency = laser_frequency * compute_doppler_shift_factor(
            gamma, ELECTRON_MASS, ELECTRON_CHARGE, a_0
        )

    coords_path = run_dir / "detector_local_coords.npy"
    local_coords_2d = np.load(coords_path) if coords_path.exists() else None
    detector_parameters = (
        detector_parameters_from_config(cfg, local_coords_2d)
        if ("detector_parameters" in cfg or local_coords_2d is not None)
        else None
    )

    generated: list[Path] = []
    init_pos_path = run_dir / "initial_positions.npy"
    init_mom_path = run_dir / "initial_momenta.npy"
    final_pos_path = run_dir / "final_positions.npy"
    final_mom_path = run_dir / "final_momenta.npy"

    if (
        init_pos_path.exists()
        and init_mom_path.exists()
        and detector_parameters is not None
    ):
        init_pos = np.load(init_pos_path)
        init_mom = np.load(init_mom_path)
        if local_coords_2d is not None:
            detector_distance = abs(float(local_coords_2d[0, 0, 2]))
        elif "spectrum_measurement_position" in cfg:
            detector_distance = abs(float(cfg["spectrum_measurement_position"][2]))
        else:
            detector_distance = 25_000.0 * laser_wavelength
        detector_grid = build_detector_grid(
            detector_parameters, distance=detector_distance, direction=-1
        )
        fig = plt.figure(figsize=(8, 5), dpi=300)
        plot_experimental_setup(
            fig,
            init_pos,
            init_mom,
            detector_parameters,
            detector_grid.lab_positions_flat,
            style=resolved_style,
        )
        stem = out_dir / "experimental_setup"
        save_figure(fig, stem, formats=resolved_style.formats)
        generated.append(stem)

    if init_pos_path.exists() and final_mom_path.exists():
        init_pos = np.load(init_pos_path)
        final_mom = np.load(final_mom_path)
        init_pos_3d = init_pos[:, 1:4] if init_pos.shape[-1] == 4 else init_pos
        fig = plt.figure(dpi=200)
        plot_final_momentum_distribution(
            fig, init_pos_3d, waist_radius, final_mom[:, 3], style=resolved_style
        )
        stem = out_dir / "final_momenta"
        save_figure(fig, stem, formats=resolved_style.formats)
        generated.append(stem)

    if init_pos_path.exists() and final_pos_path.exists() and final_mom_path.exists():
        init_pos = np.load(init_pos_path)
        final_pos = np.load(final_pos_path)
        final_mom = np.load(final_mom_path)
        init_pos_3d = init_pos[:, 1:4] if init_pos.shape[-1] == 4 else init_pos
        angular_momenta = compute_particle_angular_momentum_z(final_pos, final_mom)
        fig = plt.figure(dpi=200)
        plot_angular_momentum_distribution(
            fig,
            init_pos_3d,
            waist_radius,
            np.asarray(angular_momenta),
            style=resolved_style,
        )
        stem = out_dir / "final_angular_momenta"
        save_figure(fig, stem, formats=resolved_style.formats)
        generated.append(stem)

    spec_freq_path = run_dir / "spectrum_frequencies.npy"
    spec_E_path = run_dir / "spectrum_electric_field.npy"
    if spec_freq_path.exists() and spec_E_path.exists():
        frequencies = np.load(spec_freq_path)
        spec_E_np = np.load(spec_E_path)
        fig = plt.figure(dpi=200)
        plot_scattered_radiation_spectrum(
            fig, central_frequency, frequencies, spec_E_np, style=resolved_style
        )
        stem = out_dir / "electric_field_spectrum"
        save_figure(fig, stem, formats=resolved_style.formats)
        generated.append(stem)

    det_E_path = run_dir / "detector_electric_field.npy"
    det_dLz_path = run_dir / "detector_dL_z.npy"
    weights_path = run_dir / "detector_area_weights.npy"
    area_weights = (
        np.load(weights_path)
        if weights_path.exists()
        else (
            infer_detector_area_weights(local_coords_2d, detector_parameters)
            if local_coords_2d is not None
            else None
        )
    )

    if det_E_path.exists() and detector_parameters is not None:
        det_E = np.load(det_E_path)
        save_detector_field_component_plots(
            out_dir,
            det_E,
            detector_parameters,
            waist_radius,
            formats=resolved_style.formats,
            local_coords_2d=local_coords_2d,
            style=resolved_style,
        )
        for comp in ("x", "y", "z", "norm"):
            generated.append(out_dir / f"electric_field_{comp}")

        if local_coords_2d is not None and det_dLz_path.exists():
            dL_z = np.load(det_dLz_path)
            wavenumber = central_frequency / SPEED_OF_LIGHT
            fig = plt.figure(dpi=200)
            plot_detector_radiation_and_oam(
                fig,
                local_coords_2d,
                det_E,
                dL_z,
                laser_wavelength,
                wave_number=wavenumber,
                area_weights=area_weights,
                detector_parameters=detector_parameters,
                style=resolved_style,
            )
            stem = out_dir / "detector_radiation_and_oam"
            save_figure(fig, stem, formats=resolved_style.formats)
            generated.append(stem)

            fig = plt.figure(figsize=(7, 6), dpi=200)
            plot_detector_oam_density(
                fig,
                local_coords_2d,
                dL_z,
                laser_wavelength,
                area_weights=area_weights,
                detector_parameters=detector_parameters,
                style=resolved_style,
            )
            oam_stem = out_dir / "detector_oam_density"
            save_figure(fig, oam_stem, formats=resolved_style.formats)
            generated.append(oam_stem)

            fig = plt.figure(figsize=(7, 6), dpi=200)
            plot_detector_vortex_phase(
                fig,
                local_coords_2d,
                det_E,
                laser_wavelength,
                wave_number=wavenumber,
                detector_parameters=detector_parameters,
                style=resolved_style,
            )
            phase_stem = out_dir / "detector_vortex_phase"
            save_figure(fig, phase_stem, formats=resolved_style.formats)
            generated.append(phase_stem)

    if not generated:
        raise FileNotFoundError(
            f"No plottable simulation data found in '{run_dir}'."
        )
    return generated


def plot_doppler_shift_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
) -> list[Path]:
    """Generates Doppler shift study plots from a saved simulation run directory."""
    resolved_style = _resolve_style(style)
    out_dir = _resolve_out_dir(run_dir, output_dir)
    cfg = load_json(run_dir / "configuration.json")

    laser_cfg = cfg["laser_parameters"]
    laser_frequency = float(laser_cfg["frequency"])
    gamma = float(cfg.get("electrons_initial_gamma", 1.0))
    a_0 = float(cfg["a_0"])
    central_frequency = (
        float(cfg["central_frequency_au"])
        if "central_frequency_au" in cfg
        else laser_frequency
        * compute_doppler_shift_factor(gamma, ELECTRON_MASS, ELECTRON_CHARGE, a_0)
    )

    frequencies = np.load(run_dir / "spectrum_frequencies.npy")
    spectrum = np.load(run_dir / "spectrum_electric_field.npy")

    fig = plt.figure(dpi=200)
    plot_scattered_radiation_spectrum(
        fig, central_frequency, frequencies, spectrum, style=resolved_style
    )
    stem = out_dir / "electric_field_spectrum"
    save_figure(fig, stem, formats=resolved_style.formats)
    return [stem]


def plot_single_electron_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
) -> list[Path]:
    """Generates single-electron trajectory diagnostic plots from a saved run directory."""
    resolved_style = _resolve_style(style)
    out_dir = _resolve_out_dir(run_dir, output_dir)
    cfg = load_json(run_dir / "configuration.json")

    laser_frequency = float(cfg["laser_parameters"]["frequency"])
    pulse_cfg = cfg["pulse_parameters"]
    phi_0 = float(pulse_cfg["phi_0"])
    tau_0 = float(pulse_cfg["tau_0"])
    peak_duration_periods = int(pulse_cfg["peak_duration_periods"])

    with np.load(run_dir / "trajectory.npz") as traj:
        timestamps = np.asarray(traj["timestamps"])
        positions = np.asarray(traj["positions"])
        momenta = np.asarray(traj["momenta"])
        oscillatory_kernel_exponents = np.asarray(traj["oscillatory_kernel_exponents"])
        electric_field_multipliers = np.asarray(traj["electric_field_multipliers"])
        magnetic_field_multipliers = np.asarray(traj["magnetic_field_multipliers"])

    generated: list[Path] = []

    phi = np.linspace(0.0, 10.0 * tau_0 + peak_duration_periods * tau_0, 1000)
    envelope = _gaussian_envelope_with_flat_peak_np(
        phi, phi_0, tau_0, peak_duration_periods
    )
    fig = plt.figure(dpi=200)
    plot_laser_pulse_envelope(
        fig, phi / ((2 * pi) / laser_frequency), envelope, style=resolved_style
    )
    stem = out_dir / "laser_pulse_envelope"
    save_figure(fig, stem, formats=resolved_style.formats)
    generated.append(stem)

    fig = plt.figure()
    plot_trajectory_positions(fig, timestamps, positions, style=resolved_style)
    stem = out_dir / "trajectory_positions"
    save_figure(fig, stem, formats=resolved_style.formats)
    generated.append(stem)

    fig = plt.figure()
    plot_trajectory_momenta(fig, timestamps, momenta, style=resolved_style)
    stem = out_dir / "trajectory_momenta"
    save_figure(fig, stem, formats=resolved_style.formats)
    generated.append(stem)

    fig = plt.figure(dpi=200)
    plot_oscillatory_kernel_exponents(
        fig, timestamps, oscillatory_kernel_exponents, style=resolved_style
    )
    stem = out_dir / "oscillatory_kernel_exponents"
    save_figure(fig, stem, formats=resolved_style.formats)
    generated.append(stem)

    fig = plt.figure(dpi=200)
    plot_oscillatory_kernel(
        fig, timestamps, oscillatory_kernel_exponents, style=resolved_style
    )
    stem = out_dir / "oscillatory_kernel"
    save_figure(fig, stem, formats=resolved_style.formats)
    generated.append(stem)

    fig = plt.figure(dpi=200)
    plot_field_multipliers(
        fig,
        timestamps,
        electric_field_multipliers,
        field_symbol="E",
        title="Multiplier in the electric field integral",
        style=resolved_style,
    )
    stem = out_dir / "electric_field_multipliers"
    save_figure(fig, stem, formats=resolved_style.formats)
    generated.append(stem)

    fig = plt.figure(dpi=200)
    plot_field_multipliers(
        fig,
        timestamps,
        magnetic_field_multipliers,
        field_symbol="B",
        title="Multiplier in the magnetic field integral",
        style=resolved_style,
    )
    stem = out_dir / "magnetic_field_multipliers"
    save_figure(fig, stem, formats=resolved_style.formats)
    generated.append(stem)

    return generated


def _plot_nanofiber_common(
    run_dir: Path,
    out_dir: Path,
    cfg: dict[str, Any],
    style: PlotStyle,
    *,
    detector_title: str,
    detector_prefix: str,
    spectrum_filename: str,
    default_spectrum_frequency: float,
) -> list[Path]:
    laser_cfg = cfg.get("laser_parameters", {})
    laser_frequency = float(laser_cfg.get("frequency", DEFAULT_LASER_FREQUENCY))
    laser_wavelength = float(
        laser_cfg.get(
            "wavelength",
            cfg.get("laser_wavelength", (2 * pi * SPEED_OF_LIGHT) / laser_frequency),
        )
    )
    laser_period = float(cfg.get("laser_period", (2 * pi) / laser_frequency))
    waist_radius = float(
        laser_cfg.get(
            "waist_radius",
            float(cfg.get("waist_radius_lambda", 3.0)) * laser_wavelength,
        )
    )
    fiber_radius = float(cfg.get("fiber_radius_lambda", 0.5)) * laser_wavelength
    fiber_length = float(cfg.get("fiber_length_lambda", 15.0)) * laser_wavelength
    t_final_periods = float(cfg["t_final_periods"])
    j_z = int(cfg["j_z"])

    generated: list[Path] = []

    snapshots_path = run_dir / "snapshots.npz"
    if snapshots_path.exists():
        snapshots = _load_snapshots_npz(snapshots_path)
        if snapshots:
            save_nanofiber_snapshot_plots(
                out_dir,
                snapshots,
                laser_wavelength,
                fiber_radius,
                fiber_length,
                waist_radius,
                j_z,
                style=style,
            )
            for snap in snapshots:
                t_label = f"{snap.time:.1f}T0"
                generated.extend(
                    [
                        out_dir / f"microbunching_spatial_{t_label}",
                        out_dir / f"phase_space_{t_label}",
                        out_dir / f"transverse_profile_{t_label}",
                    ]
                )

    final_pos_path = run_dir / "final_positions.npy"
    final_mom_path = run_dir / "final_momenta.npy"
    lz_history_path = run_dir / "lz_history.npy"
    if final_pos_path.exists() and final_mom_path.exists():
        final_pos = np.load(final_pos_path)
        final_mom = np.load(final_mom_path)
        lz_history = [np.load(lz_history_path)] if lz_history_path.exists() else []
        save_nanofiber_final_plots(
            out_dir,
            final_pos,
            final_mom,
            lz_history,
            laser_wavelength,
            laser_period,
            t_final_periods,
            j_z,
            style=style,
        )
        generated.extend(
            [out_dir / "final_energy_spectrum", out_dir / "transverse_vortex"]
        )
        if lz_history:
            generated.append(out_dir / "bam_evolution")

    pos_path = (
        run_dir / "detector_positions.npy"
        if (run_dir / "detector_positions.npy").exists()
        else run_dir / "detector_local_coords.npy"
    )
    det_E_path = run_dir / "detector_electric_field.npy"
    det_dLz_path = run_dir / "detector_dL_z.npy"
    weights_path = run_dir / "detector_area_weights.npy"

    if pos_path.exists() and det_E_path.exists() and det_dLz_path.exists():
        det_pos_2d = np.load(pos_path)
        det_E_2d = np.load(det_E_path)
        dL_z = np.load(det_dLz_path)
        det_params = (
            detector_parameters_from_config(cfg, det_pos_2d)
            if ("detector_parameters" in cfg or det_pos_2d is not None)
            else None
        )
        area_weights = (
            np.load(weights_path)
            if weights_path.exists()
            else infer_detector_area_weights(det_pos_2d, det_params)
        )

        fig = plt.figure(dpi=200)
        plot_detector_radiation_and_oam(
            fig,
            det_pos_2d,
            det_E_2d,
            dL_z,
            laser_wavelength,
            title=detector_title,
            area_weights=area_weights,
            detector_parameters=det_params,
            style=style,
        )
        rad_stem = out_dir / f"{detector_prefix}detector_radiation_and_oam"
        save_figure(fig, rad_stem, formats=style.formats)
        generated.append(rad_stem)

        fig = plt.figure(figsize=(7, 6), dpi=200)
        plot_detector_oam_density(
            fig,
            det_pos_2d,
            dL_z,
            laser_wavelength,
            area_weights=area_weights,
            detector_parameters=det_params,
            style=style,
        )
        oam_stem = out_dir / f"{detector_prefix}detector_oam_density"
        save_figure(fig, oam_stem, formats=style.formats)
        generated.append(oam_stem)

        fig = plt.figure(figsize=(7, 6), dpi=200)
        plot_detector_vortex_phase(
            fig,
            det_pos_2d,
            det_E_2d,
            laser_wavelength,
            detector_parameters=det_params,
            style=style,
        )
        phase_stem = out_dir / f"{detector_prefix}detector_vortex_phase"
        save_figure(fig, phase_stem, formats=style.formats)
        generated.append(phase_stem)

    spec_freq_path = run_dir / "spectrum_frequencies.npy"
    spec_E_path = run_dir / "spectrum_electric_field.npy"
    if spec_freq_path.exists() and spec_E_path.exists():
        frequencies = np.load(spec_freq_path)
        spec_E = np.load(spec_E_path)
        fig = plt.figure(dpi=200)
        plot_scattered_radiation_spectrum(
            fig, default_spectrum_frequency, frequencies, spec_E, style=style
        )
        spec_stem = out_dir / spectrum_filename
        save_figure(fig, spec_stem, formats=style.formats)
        generated.append(spec_stem)

    return generated


def plot_nanofiber_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
) -> list[Path]:
    """Generates nanofiber attosecond bunching and radiation plots from a saved run directory."""
    resolved_style = _resolve_style(style)
    out_dir = _resolve_out_dir(run_dir, output_dir)
    cfg = load_json(run_dir / "configuration.json")

    laser_cfg = cfg["laser_parameters"]
    laser_frequency = float(laser_cfg["frequency"])
    azimuthal_index = int(laser_cfg["azimuthal_index"])
    j_z = int(cfg["j_z"])
    sigma = j_z - azimuthal_index
    rad_freq = float(cfg["radiation_frequency"])

    generated = _plot_nanofiber_common(
        run_dir,
        out_dir,
        cfg,
        resolved_style,
        detector_title=f"Detector radiation at $\\omega = {rad_freq / laser_frequency:.1f} \\omega_0$ ($l={azimuthal_index}, \\sigma={sigma} \\to j_z={j_z}$)",
        detector_prefix="",
        spectrum_filename="scattered_radiation_spectrum",
        default_spectrum_frequency=rad_freq,
    )
    if not generated:
        raise FileNotFoundError(
            f"No plottable simulation data found in '{run_dir}'."
        )
    return generated


def plot_two_stage_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
) -> list[Path]:
    """Generates two-stage nanofiber + probe collision plots from a saved run directory."""
    resolved_style = _resolve_style(style)
    out_dir = _resolve_out_dir(run_dir, output_dir)
    cfg = load_json(run_dir / "configuration.json")

    j_z = int(cfg["j_z"])
    omega_high = float(cfg["omega_high_au"])
    photon_energy_high_kev = float(cfg["photon_energy_high_kev"])

    generated = _plot_nanofiber_common(
        run_dir,
        out_dir,
        cfg,
        resolved_style,
        detector_title=f"X-ray radiation at $\\hbar\\omega = {photon_energy_high_kev:.2f}\\text{{ keV}}$ ($j_z = {j_z}$)",
        detector_prefix="high_freq_",
        spectrum_filename="high_freq_radiation_spectrum",
        default_spectrum_frequency=omega_high,
    )
    if not generated:
        raise FileNotFoundError(
            f"No plottable simulation data found in '{run_dir}'."
        )
    return generated
