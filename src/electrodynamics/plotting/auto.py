from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import pi
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from electrodynamics.analysis.angular_momentum import (
    compute_oam_tilt_angle_chen,
    compute_particle_angular_momentum_z,
)
from electrodynamics.analysis.lg_modes import PhaseReference, analyze_run_lg_modes
from electrodynamics.constants import SPEED_OF_LIGHT, au_energy_to_ev
from electrodynamics.detectors.geometries import DiskDetector, RectDetector
from electrodynamics.detectors.placement import FixedPlacement
from electrodynamics.engine.observables import Detector2D, PointSpectrum
from electrodynamics.io.run_store import RunStore
from electrodynamics.io.serialization import from_json_compatible
from electrodynamics.optics import PulseEnvelope
from electrodynamics.optics.beams import LaguerreGaussBeam
from electrodynamics.optics.pulses import FlatTopGaussianPulse
from electrodynamics.plotting.detector import (
    infer_detector_area_weights,
    plot_detector_oam_density,
    plot_detector_radiation_and_oam,
    plot_detector_transverse_oam_density,
    plot_detector_vortex_phase,
    save_detector_field_component_plots,
)
from electrodynamics.plotting.diagnostics import (
    plot_oam_noncollinearity_tilt_curves,
    plot_oam_noncollinearity_vector_diagram,
)
from electrodynamics.plotting.lg_modes import (
    plot_lg_field_reconstruction,
    plot_lg_modal_spectrum,
)
from electrodynamics.plotting.particles import (
    plot_angular_momentum_distribution,
    plot_experimental_setup,
    plot_field_multipliers,
    plot_final_momentum_distribution,
    plot_oscillatory_kernel,
    plot_oscillatory_kernel_exponents,
    plot_trajectory_momenta,
    plot_trajectory_positions,
    save_nanofiber_final_plots,
    save_nanofiber_snapshot_plots,
)
from electrodynamics.plotting.scaling import plot_effective_intensity_run
from electrodynamics.plotting.spectra import (
    RadialSpectrumPanel,
    load_radial_spectrum_from_run,
    plot_laser_pulse_envelope,
    plot_radial_spectrum_panels,
    plot_scattered_radiation_spectrum,
)
from electrodynamics.plotting.style import PlotStyle, _resolve_style, save_figure
from electrodynamics.targets.geometries import NanofiberGeometry, ThinSheetGeometry


@dataclass(frozen=True)
class _SnapshotRecord:
    time: float
    positions: np.ndarray
    momenta: np.ndarray


def _all_formats_exist(stem: Path, formats: tuple[str, ...]) -> bool:
    return all(Path(f"{stem}.{ext}").is_file() for ext in formats)


def _infer_detector_geometry(
    local_coords_2d: np.ndarray, config: Any | None = None
) -> DiskDetector | RectDetector:
    if config is not None:
        for obs in config.observables:
            if isinstance(obs, Detector2D):
                placement = obs.placement
                if not isinstance(placement, FixedPlacement):
                    continue
                if isinstance(placement.geometry, (DiskDetector, RectDetector)):
                    return placement.geometry

    x = local_coords_2d[..., 0]
    y = local_coords_2d[..., 1]
    r = np.hypot(x, y)

    if not np.allclose(x[:, :1], x) and np.allclose(r[:, :1], r):
        return DiskDetector(
            radius=float(np.max(r)),
            num_radial=local_coords_2d.shape[0],
            num_azimuthal=local_coords_2d.shape[1],
        )

    return RectDetector(
        width=float(np.max(x) - np.min(x)),
        height=float(np.max(y) - np.min(y)),
        grid_size_x=local_coords_2d.shape[0],
        grid_size_y=local_coords_2d.shape[1],
    )


def _infer_j_z(beam: Any, metadata: dict[str, Any]) -> int:
    if "j_z" in metadata:
        return int(metadata["j_z"])
    l_idx = int(beam.azimuthal_index) if isinstance(beam, LaguerreGaussBeam) else 0
    # LEFT_CIRCULAR has polarization.y = -i/sqrt(2) -> sigma = +1;
    # RIGHT_CIRCULAR has polarization.y = +i/sqrt(2) -> sigma = -1.
    comp_y = beam.polarization.y
    if abs(np.imag(comp_y)) > 0.5:
        sigma = -1 if np.imag(comp_y) > 0 else 1
    else:
        sigma = 0
    return l_idx + sigma


def _maybe_save(
    fig: Figure | Any,
    stem: Path,
    formats: tuple[str, ...],
    generated: list[Path],
) -> None:
    save_figure(fig, stem, formats=formats)
    generated.append(stem)


def plot_run(
    run_dir: Path,
    *,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
    formats: Sequence[str] | None = None,
    extended_oam: bool = False,
    lg_modes: bool = False,
    lg_phase_reference: PhaseReference = "spherical-subtracted",
    force: bool = False,
) -> list[Path]:
    """Generates figures automatically by inspecting a ``RunStore``'s saved config
    and available observables (or effective-intensity standalone run output).
    """
    if (run_dir / "effective_intensity_summary.json").is_file() and not (
        run_dir / "config.json"
    ).is_file():
        resolved_style = _resolve_style(style)
        if formats is not None:
            resolved_style = replace(resolved_style, formats=tuple(formats))
        return plot_effective_intensity_run(
            run_dir, output_dir=output_dir, style=resolved_style
        )

    store = RunStore.open(run_dir)
    out_dir = store.plots_dir if output_dir is None else output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_style = _resolve_style(style)
    if formats is not None:
        resolved_style = replace(resolved_style, formats=tuple(formats))
    fmts = resolved_style.formats

    raw = store.load_config()
    cfg = from_json_compatible(raw["config"])
    kin = from_json_compatible(raw["kinematics"])
    meta = dict(raw.get("metadata", {}))

    primary = cfg.fields.primary_pulse()
    beam = primary.beam
    wavelength = kin.laser_wavelength_au
    period = kin.laser_period_au
    waist = float(getattr(beam, "waist_radius", wavelength))
    j_z = _infer_j_z(beam, meta)
    t_final_periods = float((cfg.time.end_time - cfg.time.start_time) / period)

    generated: list[Path] = []

    # 1. Nanofiber / particle snapshots
    if store.has_observable("snapshots") and isinstance(
        cfg.target.geometry, NanofiberGeometry
    ):
        snap_data = store.load_observable("snapshots")
        times = np.asarray(snap_data["times"])
        positions = np.asarray(snap_data["positions"])
        momenta = np.asarray(snap_data["momenta"])
        records = [
            _SnapshotRecord(
                time=float(times[i] / period),
                positions=positions[i],
                momenta=momenta[i],
            )
            for i in range(len(times))
        ]
        if records:
            save_nanofiber_snapshot_plots(
                out_dir,
                records,
                wavelength,
                cfg.target.geometry.radius,
                cfg.target.geometry.length,
                waist,
                j_z,
                style=resolved_style,
            )
            for rec in records:
                t_label = f"{rec.time:.1f}T0"
                generated.extend(
                    [
                        out_dir / f"microbunching_spatial_{t_label}",
                        out_dir / f"phase_space_{t_label}",
                        out_dir / f"transverse_profile_{t_label}",
                    ]
                )

    # 2. Particle distributions & nanofiber final diagnostics
    det2d_data = (
        store.load_observable("detector_2d")
        if store.has_observable("detector_2d")
        else None
    )
    if store.has_observable("particles"):
        pdata = store.load_observable("particles")
        init_pos = np.asarray(pdata["initial_positions"])
        init_mom = np.asarray(pdata["initial_momenta"])
        final_pos = np.asarray(pdata["final_positions"])
        final_mom = np.asarray(pdata["final_momenta"])

        if len(init_pos) > 1:
            if isinstance(cfg.target.geometry, NanofiberGeometry):
                oam_hist = (
                    store.load_observable("oam_history")
                    if store.has_observable("oam_history")
                    else None
                )
                lz_hist = (
                    [np.asarray(oam_hist["total_lz"])] if oam_hist is not None else []
                )
                oam_times = (
                    np.asarray(oam_hist["times"]) if oam_hist is not None else None
                )
                save_nanofiber_final_plots(
                    out_dir,
                    final_pos,
                    final_mom,
                    lz_hist,
                    wavelength,
                    period,
                    t_final_periods,
                    j_z,
                    style=resolved_style,
                    timestamps=oam_times,
                )
                generated.extend(
                    [out_dir / "final_energy_spectrum", out_dir / "transverse_vortex"]
                )
                if lz_hist:
                    generated.append(out_dir / "bam_evolution")

            if det2d_data is not None and isinstance(
                cfg.target.geometry, ThinSheetGeometry
            ):
                local_coords_2d = np.asarray(det2d_data["local_coords_2d"])
                det_geom = _infer_detector_geometry(local_coords_2d, cfg)
                lab_flat = np.asarray(det2d_data["lab_positions"]).reshape(-1, 3)
                stem = out_dir / "experimental_setup"
                if force or not _all_formats_exist(stem, fmts):
                    fig = plt.figure(figsize=(8, 5), dpi=300)
                    plot_experimental_setup(
                        fig,
                        init_pos,
                        init_mom,
                        det_geom,
                        lab_flat,
                        style=resolved_style,
                    )
                    _maybe_save(fig, stem, fmts, generated)
                else:
                    generated.append(stem)

            if not isinstance(cfg.target.geometry, NanofiberGeometry):
                init_pos_3d = init_pos[:, 1:4] if init_pos.shape[-1] == 4 else init_pos
                if float(np.ptp(final_mom[:, 3])) > 0.0:
                    stem = out_dir / "final_momenta"
                    if force or not _all_formats_exist(stem, fmts):
                        fig = plt.figure(dpi=200)
                        plot_final_momentum_distribution(
                            fig,
                            init_pos_3d,
                            waist,
                            final_mom[:, 3],
                            style=resolved_style,
                        )
                        _maybe_save(fig, stem, fmts, generated)
                    else:
                        generated.append(stem)

                lz_vals = np.asarray(
                    compute_particle_angular_momentum_z(final_pos, final_mom)
                )
                if float(np.max(np.abs(lz_vals))) > 0.0:
                    stem = out_dir / "final_angular_momenta"
                    if force or not _all_formats_exist(stem, fmts):
                        fig = plt.figure(dpi=200)
                        plot_angular_momentum_distribution(
                            fig, init_pos_3d, waist, lz_vals, style=resolved_style
                        )
                        _maybe_save(fig, stem, fmts, generated)
                    else:
                        generated.append(stem)

    # 3. 2D Detector maps & optional extended OAM diagnostics
    if det2d_data is not None:
        local_coords_2d = np.asarray(det2d_data["local_coords_2d"])
        det_geom = _infer_detector_geometry(local_coords_2d, cfg)
        det_E = np.asarray(det2d_data["electric_field"])
        dL_z = np.asarray(det2d_data["dL_z"])
        freq = float(det2d_data["frequency"])
        wavenumber = freq / SPEED_OF_LIGHT
        area_weights = (
            np.asarray(det2d_data["area_weights_2d"])
            if "area_weights_2d" in det2d_data
            else infer_detector_area_weights(local_coords_2d, det_geom)
        )

        energy_ev = au_energy_to_ev(freq)
        energy_label = (
            f"{energy_ev / 1e3:.2f}\\,\\mathrm{{keV}}"
            if energy_ev >= 1e3
            else f"{energy_ev:.1f}\\,\\mathrm{{eV}}"
        )
        rad_title = (
            f"Reflected Vortex Beam ($\\gamma={kin.gamma:.2f},\\; "
            f"\\theta_{{\\mathrm{{in}}}}={np.degrees(kin.incidence_angle_rad):.0f}^\\circ "
            f"\\to {energy_label}$)"
        )

        stem = out_dir / "detector_radiation_and_oam"
        if force or not _all_formats_exist(stem, fmts):
            fig = plt.figure(dpi=200)
            plot_detector_radiation_and_oam(
                fig,
                local_coords_2d,
                det_E,
                dL_z,
                wavelength,
                title=rad_title,
                wave_number=wavenumber,
                area_weights=area_weights,
                detector_parameters=det_geom,
                style=resolved_style,
            )
            _maybe_save(fig, stem, fmts, generated)
        else:
            generated.append(stem)

        oam_stem = out_dir / "detector_oam_density"
        if force or not _all_formats_exist(oam_stem, fmts):
            fig = plt.figure(figsize=(7, 6), dpi=200)
            plot_detector_oam_density(
                fig,
                local_coords_2d,
                dL_z,
                wavelength,
                area_weights=area_weights,
                detector_parameters=det_geom,
                style=resolved_style,
            )
            _maybe_save(fig, oam_stem, fmts, generated)
        else:
            generated.append(oam_stem)

        phase_stem = out_dir / "detector_vortex_phase"
        if force or not _all_formats_exist(phase_stem, fmts):
            fig = plt.figure(figsize=(7, 6), dpi=200)
            plot_detector_vortex_phase(
                fig,
                local_coords_2d,
                det_E,
                wavelength,
                wave_number=wavenumber,
                detector_parameters=det_geom,
                style=resolved_style,
            )
            _maybe_save(fig, phase_stem, fmts, generated)
        else:
            generated.append(phase_stem)

        if force or any(
            not _all_formats_exist(out_dir / f"electric_field_{c}", fmts)
            for c in ("x", "y", "z", "norm")
        ):
            save_detector_field_component_plots(
                out_dir,
                det_E,
                det_geom,
                waist,
                formats=fmts,
                local_coords_2d=local_coords_2d,
                style=resolved_style,
            )
        for comp in ("x", "y", "z", "norm"):
            generated.append(out_dir / f"electric_field_{comp}")

        if extended_oam:
            theta_re_v, phi_v, theta_tilt_v, _, _ = compute_oam_tilt_angle_chen(
                kin.gamma, kin.incidence_angle_rad
            )
            theta_in_deg = float(np.degrees(kin.incidence_angle_rad))

            vec_stem = out_dir / "extended_oam_vector_configuration"
            if force or not _all_formats_exist(vec_stem, fmts):
                fig = plt.figure(figsize=(7, 6), dpi=300)
                plot_oam_noncollinearity_vector_diagram(
                    fig,
                    beta=kin.beta,
                    gamma=kin.gamma,
                    theta_in_deg=theta_in_deg,
                    theta_in=kin.incidence_angle_rad,
                    theta_re=theta_re_v,
                    phi=phi_v,
                    theta_tilt=theta_tilt_v,
                    style=resolved_style,
                )
                _maybe_save(fig, vec_stem, fmts, generated)
            else:
                generated.append(vec_stem)

            curve_stem = out_dir / "extended_oam_tilt_angles"
            if force or not _all_formats_exist(curve_stem, fmts):
                fig = plt.figure(figsize=(7, 6), dpi=300)
                plot_oam_noncollinearity_tilt_curves(
                    fig,
                    beta=kin.beta,
                    gamma=kin.gamma,
                    theta_in_deg=theta_in_deg,
                    phi=phi_v,
                    theta_tilt=theta_tilt_v,
                    style=resolved_style,
                )
                _maybe_save(fig, curve_stem, fmts, generated)
            else:
                generated.append(curve_stem)

            stov_stem = out_dir / "extended_oam_transverse_oam_density"
            if force or not _all_formats_exist(stov_stem, fmts):
                fig = plt.figure(figsize=(7, 6), dpi=300)
                plot_detector_transverse_oam_density(
                    fig,
                    local_coords_2d,
                    dL_z,
                    theta_tilt=theta_tilt_v,
                    laser_wavelength=wavelength,
                    detector_parameters=det_geom,
                    style=resolved_style,
                )
                _maybe_save(fig, stov_stem, fmts, generated)
            else:
                generated.append(stov_stem)

        if lg_modes:
            spec_stem = out_dir / "lg_modal_spectrum"
            rec_stem = out_dir / "lg_field_reconstruction"
            if (
                force
                or not _all_formats_exist(spec_stem, fmts)
                or not _all_formats_exist(rec_stem, fmts)
            ):
                lg_report = analyze_run_lg_modes(
                    store, phase_reference=lg_phase_reference, save=True
                )
                if force or not _all_formats_exist(spec_stem, fmts):
                    fig = plt.figure(dpi=200)
                    plot_lg_modal_spectrum(
                        fig,
                        lg_report.decomposition,
                        target_mode=(lg_report.target_p, lg_report.target_l),
                        style=resolved_style,
                    )
                    _maybe_save(fig, spec_stem, fmts, generated)
                else:
                    generated.append(spec_stem)

                if force or not _all_formats_exist(rec_stem, fmts):
                    fig = plt.figure(dpi=200)
                    plot_lg_field_reconstruction(
                        fig,
                        local_coords_2d,
                        det_E,
                        lg_report.decomposition,
                        laser_wavelength=wavelength,
                        detector_parameters=det_geom,
                        style=resolved_style,
                    )
                    _maybe_save(fig, rec_stem, fmts, generated)
                else:
                    generated.append(rec_stem)
            else:
                generated.extend([spec_stem, rec_stem])

    # 4. Point spectrum
    if store.has_observable("spectrum"):
        sdata = store.load_observable("spectrum")
        frequencies = np.asarray(sdata["frequencies"])
        spec_E = np.asarray(sdata["electric_field"])
        spec_obs = next(
            (o for o in cfg.observables if isinstance(o, PointSpectrum)), None
        )
        central_freq = (
            float(spec_obs.central_frequency)
            if spec_obs is not None and spec_obs.central_frequency is not None
            else kin.reflected_frequency_au
        )
        stem = out_dir / "electric_field_spectrum"
        if force or not _all_formats_exist(stem, fmts):
            fig = plt.figure(dpi=200)
            plot_scattered_radiation_spectrum(
                fig, central_freq, frequencies, spec_E, style=resolved_style
            )
            _maybe_save(fig, stem, fmts, generated)
        else:
            generated.append(stem)

    # 5. Radial spectrum (or multifreq detector radial cut)
    if store.has_observable("radial_spectrum") or store.has_observable(
        "detector_multifreq"
    ):
        stem = out_dir / "radial_spectrum"
        if force or not _all_formats_exist(stem, fmts):
            radial_data = load_radial_spectrum_from_run(run_dir)
            fig = plot_radial_spectrum_panels(
                [RadialSpectrumPanel(primary=radial_data)], style=resolved_style
            )
            _maybe_save(fig, stem, fmts, generated)
        else:
            generated.append(stem)

    # 6. Single-electron trajectory diagnostics
    if store.has_observable("trajectory"):
        tdata = store.load_observable("trajectory")
        timestamps = np.asarray(tdata["timestamps"])
        positions = np.asarray(tdata["positions"])
        momenta = np.asarray(tdata["momenta"])
        kernel_exp = np.asarray(tdata["oscillatory_kernel_exponents"])
        e_mult = np.asarray(tdata["electric_field_multipliers"])
        b_mult = np.asarray(tdata["magnetic_field_multipliers"])

        env = primary.envelope
        assert isinstance(env, PulseEnvelope)

        if isinstance(env, FlatTopGaussianPulse):
            max_phi = (
                env.phi_0 + 10.0 * env.tau_0 + env.peak_duration_periods * env.tau_0
            )
        else:
            max_phi = max(float(cfg.time.end_time - cfg.time.start_time), 10.0 * period)

        phi_arr = np.linspace(0.0, max_phi, 1000)
        env_vals = np.asarray(
            [float(env.evaluate(jnp.asarray(ph))) for ph in phi_arr], dtype=np.float64
        )
        env_stem = out_dir / "laser_pulse_envelope"
        if force or not _all_formats_exist(env_stem, fmts):
            fig = plt.figure(dpi=200)
            plot_laser_pulse_envelope(
                fig,
                phi_arr / ((2.0 * pi) / beam.frequency),
                env_vals,
                style=resolved_style,
            )
            _maybe_save(fig, env_stem, fmts, generated)
        else:
            generated.append(env_stem)

        for stem_name, fn in (
            (
                "trajectory_positions",
                lambda f: plot_trajectory_positions(
                    f, timestamps, positions, style=resolved_style
                ),
            ),
            (
                "trajectory_momenta",
                lambda f: plot_trajectory_momenta(
                    f, timestamps, momenta, style=resolved_style
                ),
            ),
            (
                "oscillatory_kernel_exponents",
                lambda f: plot_oscillatory_kernel_exponents(
                    f, timestamps, kernel_exp, style=resolved_style
                ),
            ),
            (
                "oscillatory_kernel",
                lambda f: plot_oscillatory_kernel(
                    f, timestamps, kernel_exp, style=resolved_style
                ),
            ),
            (
                "electric_field_multipliers",
                lambda f: plot_field_multipliers(
                    f,
                    timestamps,
                    e_mult,
                    "E",
                    "Multiplier in the electric field integral",
                    style=resolved_style,
                ),
            ),
            (
                "magnetic_field_multipliers",
                lambda f: plot_field_multipliers(
                    f,
                    timestamps,
                    b_mult,
                    "B",
                    "Multiplier in the magnetic field integral",
                    style=resolved_style,
                ),
            ),
        ):
            stem = out_dir / stem_name
            if force or not _all_formats_exist(stem, fmts):
                fig = plt.figure(dpi=200)
                fn(fig)
                _maybe_save(fig, stem, fmts, generated)
            else:
                generated.append(stem)

    _ = FixedPlacement
    if not generated:
        raise FileNotFoundError(f"No plottable simulation data found in '{run_dir}'.")
    return generated
