from dataclasses import dataclass
from math import pi, sqrt
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from rich import print
from scipy.interpolate import RegularGridInterpolator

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
    au_length_to_meters,
)
from electrodynamics.detector import DiskDetectorParameters, build_detector_grid
from electrodynamics.energy import compute_spectral_energy_flux
from electrodynamics.fields import (
    compute_doppler_shift_factor,
    compute_relativistic_reflection_parameters,
)
from electrodynamics.plotting import (
    EffectiveIntensityPlotData,
    PlotStyle,
    RadialSpectrumData,
    RadialSpectrumPanel,
    _resolve_style,
    infer_detector_area_weights,
    plot_angular_momentum_distribution,
    plot_detector_oam_density,
    plot_detector_radiation_and_oam,
    plot_detector_transverse_oam_density,
    plot_detector_vortex_phase,
    plot_effective_intensity_overview,
    plot_electron_intensity_distribution,
    plot_experimental_setup,
    plot_field_multipliers,
    plot_final_momentum_distribution,
    plot_incoming_laser_profile,
    plot_laser_pulse_envelope,
    plot_oam_noncollinearity_tilt_curves,
    plot_oam_noncollinearity_vector_diagram,
    plot_oscillatory_kernel,
    plot_oscillatory_kernel_exponents,
    plot_radial_spectrum_panels,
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


type ThetaStarMode = Literal["paraxial", "incident", "d4sigma", "relativistic"]
type RadialMode = Literal["slice", "azimuthal-average"]


def _format_wavelength_label(wavelength_au: float) -> str:
    wavelength_m = au_length_to_meters(wavelength_au)
    wavelength_um = wavelength_m * 1e6
    if wavelength_um >= 1.0:
        if abs(wavelength_um - round(wavelength_um)) < 0.02:
            return f"${round(wavelength_um)}\\,\\mu\\mathrm{{m}}$"
        return f"${wavelength_um:.2f}\\,\\mu\\mathrm{{m}}$"
    wavelength_nm = wavelength_m * 1e9
    if abs(wavelength_nm - 800.0) < 1.0:
        return "$800\\,\\mathrm{nm}$"
    if abs(wavelength_nm - round(wavelength_nm)) < 0.5:
        return f"${round(wavelength_nm)}\\,\\mathrm{{nm}}$"
    return f"${wavelength_nm:.1f}\\,\\mathrm{{nm}}$"


def _resolve_radial_reference_frequency(
    cfg: dict[str, Any], reference_frequency: float | None
) -> float:
    if reference_frequency is not None:
        if reference_frequency <= 0.0:
            raise ValueError(
                f"reference_frequency must be positive, got {reference_frequency}"
            )
        return float(reference_frequency)

    for key in (
        "radial_spectrum_omega_1_au",
        "reflected_frequency_au",
        "central_frequency_au",
    ):
        if key in cfg and cfg[key] is not None:
            return float(cfg[key])

    laser_cfg = cfg.get("laser_parameters")
    if isinstance(laser_cfg, dict) and "frequency" in laser_cfg:
        return float(laser_cfg["frequency"])

    raise ValueError(
        "Could not determine reference frequency omega_1 from configuration.json."
    )


def _resolve_radial_theta_star(
    cfg: dict[str, Any],
    omega_ref: float,
    theta_star: float | None,
    theta_star_mode: ThetaStarMode,
) -> float:
    if theta_star is not None:
        if theta_star <= 0.0:
            raise ValueError(f"theta_star must be positive, got {theta_star}")
        return float(theta_star)

    if (
        theta_star_mode == "paraxial"
        and "radial_spectrum_theta_star_rad" in cfg
        and cfg["radial_spectrum_theta_star_rad"] is not None
    ):
        return float(cfg["radial_spectrum_theta_star_rad"])

    if theta_star_mode == "relativistic":
        gamma = float(cfg.get("gamma", cfg.get("electrons_initial_gamma", 0.0)))
        if gamma <= 0.0:
            raise ValueError(
                "theta_star_mode='relativistic' requires gamma > 0 in configuration.json"
            )
        return 1.0 / gamma

    laser_cfg = cfg.get("laser_parameters")
    if not isinstance(laser_cfg, dict) or "waist_radius" not in laser_cfg:
        raise ValueError(
            "Could not compute theta_* from configuration.json (missing laser_parameters.waist_radius)."
        )

    w_0 = float(laser_cfg["waist_radius"])
    wavelength_0 = float(laser_cfg["wavelength"])
    wavelength_1 = (2.0 * pi * SPEED_OF_LIGHT) / omega_ref

    if theta_star_mode == "incident":
        return wavelength_0 / (pi * w_0)

    theta_0 = wavelength_1 / (pi * w_0)
    if theta_star_mode == "paraxial":
        return theta_0

    if theta_star_mode == "d4sigma":
        p = int(laser_cfg.get("radial_index", 0))
        l = int(laser_cfg.get("azimuthal_index", 0))
        return theta_0 * sqrt(2.0 * p + abs(l) + 1.0)

    raise ValueError(f"Unknown theta_star_mode '{theta_star_mode}'")


def _compute_flux_to_photon_solid_angle(
    electric_field: np.ndarray,
    magnetic_field: np.ndarray | None,
    coords_3d: np.ndarray,
    frequencies: np.ndarray,
    theta_re_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    x = coords_3d[..., 0]
    y = coords_3d[..., 1]
    z = coords_3d[..., 2]
    r_sq = x**2 + y**2 + z**2
    r_norm = np.sqrt(r_sq)
    cos_theta = np.where(r_norm > 0.0, np.abs(z) / r_norm, 1.0)

    use_poynting = magnetic_field is not None and np.isclose(theta_re_rad, 0.0)
    if use_poynting and magnetic_field is not None:
        z_sign = -1.0 if np.mean(z) <= 0.0 else 1.0
        d2U_domega_dA = compute_spectral_energy_flux(
            electric_field,
            magnetic_field,
            normal_vector=(0.0, 0.0, z_sign),
        )
        d2U_domega_dA = np.maximum(d2U_domega_dA, 0.0)
    else:
        e_sq = np.sum(np.abs(electric_field) ** 2, axis=-1)
        d2U_domega_dA = SPEED_OF_LIGHT * e_sq * cos_theta[..., None]

    freqs = np.asarray(frequencies, dtype=np.float64)
    geom_factor = (r_sq / np.maximum(cos_theta, 1e-12))[..., None]
    d2N_domega_dOmega = (geom_factor / freqs) * d2U_domega_dA
    return d2U_domega_dA, d2N_domega_dOmega


def _extract_radial_line_from_grid(
    d2N_grid: np.ndarray,
    local_coords_2d: np.ndarray,
    detector_params: object,
    radial_mode: RadialMode,
    azimuth_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    z_dist = float(np.mean(np.abs(local_coords_2d[..., 2])))
    x = local_coords_2d[..., 0]
    y = local_coords_2d[..., 1]

    if isinstance(detector_params, DiskDetectorParameters):
        radii_1d = np.hypot(x[:, 0], y[:, 0])
        angles_rad = np.arctan2(radii_1d, z_dist)
        if radial_mode == "azimuthal-average":
            return angles_rad, np.mean(d2N_grid, axis=1)
        phi_1d = np.mod(np.arctan2(y[0, :], x[0, :]), 2.0 * np.pi)
        target_phi = np.deg2rad(azimuth_deg) % (2.0 * np.pi)
        diffs = np.abs(np.angle(np.exp(1j * (phi_1d - target_phi))))
        phi_idx = int(np.argmin(diffs))
        return angles_rad, d2N_grid[:, phi_idx, :]

    xs = x[:, 0]
    ys = y[0, :]
    rho_max = min(float(np.max(np.abs(xs))), float(np.max(np.abs(ys))))
    num_radial = max(len(xs) // 2, 32)
    radii_1d = np.linspace(0.0, rho_max, num_radial)
    angles_rad = np.arctan2(radii_1d, z_dist)

    interp = RegularGridInterpolator(
        (xs, ys),
        d2N_grid,
        bounds_error=False,
        fill_value=0.0,
    )

    if radial_mode == "azimuthal-average":
        phis = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        rr, pp = np.meshgrid(radii_1d, phis, indexing="ij")
        pts = np.stack((rr * np.cos(pp), rr * np.sin(pp)), axis=-1)
        vals = interp(pts)
        return angles_rad, np.mean(vals, axis=1)

    target_phi = np.deg2rad(azimuth_deg)
    pts = np.stack(
        (radii_1d * np.cos(target_phi), radii_1d * np.sin(target_phi)), axis=-1
    )
    return angles_rad, interp(pts)


def _find_matching_frequency_file(run_dir: Path, num_freq: int) -> np.ndarray:
    candidates = (
        "detector_multifreq_frequencies.npy",
        "detector_energy_spectrum_frequencies.npy",
        "spectrum_frequencies.npy",
    )
    for name in candidates:
        path = run_dir / name
        if path.is_file():
            arr = np.asarray(np.load(path), dtype=np.float64)
            if arr.ndim == 1 and arr.shape[0] == num_freq:
                return arr

    raise FileNotFoundError(
        f"Found multi-frequency detector fields with {num_freq} frequency points in '{run_dir}', "
        f"but none of {candidates} matched shape ({num_freq},)."
    )


def _load_from_radial_npz(
    npz_path: Path,
    cfg: dict[str, Any],
    omega_ref: float,
    theta_star: float,
    wavelength_label: str,
) -> RadialSpectrumData:
    with np.load(npz_path) as data:
        keys = set(data.files)
        if "frequencies" not in keys:
            raise ValueError(
                f"'{npz_path}' must contain a 'frequencies' array; found keys {sorted(keys)}"
            )
        frequencies = np.asarray(data["frequencies"], dtype=np.float64)

        if "theta_star" in keys:
            theta_star = float(data["theta_star"])
        if "omega_1" in keys:
            omega_ref = float(data["omega_1"])

        if "angles_rad" in keys:
            angles_rad = np.asarray(data["angles_rad"], dtype=np.float64)
        elif "theta_rad" in keys:
            angles_rad = np.asarray(data["theta_rad"], dtype=np.float64)
        elif "theta_over_theta_star" in keys:
            angles_rad = (
                np.asarray(data["theta_over_theta_star"], dtype=np.float64) * theta_star
            )
        elif "radii" in keys and "detector_distance" in keys:
            radii = np.asarray(data["radii"], dtype=np.float64)
            dist = float(data["detector_distance"])
            angles_rad = np.arctan2(radii, dist)
        else:
            raise ValueError(
                f"'{npz_path}' must provide 'angles_rad', 'theta_rad', 'theta_over_theta_star', "
                "or ('radii', 'detector_distance')."
            )

        if "d2N_domega_dOmega" in keys:
            d2N = np.asarray(data["d2N_domega_dOmega"], dtype=np.float64)
        elif "d2U_domega_dOmega" in keys:
            d2U = np.asarray(data["d2U_domega_dOmega"], dtype=np.float64)
            d2N = d2U / frequencies[None, :]
        elif "electric_field" in keys:
            E_rad = np.asarray(data["electric_field"])
            B_rad = (
                np.asarray(data["magnetic_field"]) if "magnetic_field" in keys else None
            )
            if "detector_distance" in keys:
                dist = float(data["detector_distance"])
            else:
                laser_cfg = cfg.get("laser_parameters", {})
                dist = float(
                    cfg.get(
                        "actual_detector_distance_lambda",
                        cfg.get("detector_distance_lambda", 5000.0),
                    )
                ) * float(laser_cfg.get("wavelength", 1.0))
            rho = dist * np.tan(angles_rad)
            coords = np.stack(
                (rho, np.zeros_like(rho), np.full_like(rho, -abs(dist))), axis=-1
            )
            _, d2N = _compute_flux_to_photon_solid_angle(
                E_rad,
                B_rad,
                coords,
                frequencies,
                theta_re_rad=float(cfg.get("theta_re_rad", 0.0)),
            )
        else:
            raise ValueError(
                f"'{npz_path}' must provide 'd2N_domega_dOmega', 'd2U_domega_dOmega', or 'electric_field'."
            )

        if "dN_domega" in keys:
            dN = np.asarray(data["dN_domega"], dtype=np.float64)
        elif "dU_domega" in keys:
            dN = np.asarray(data["dU_domega"], dtype=np.float64) / frequencies
        else:
            dN = np.asarray(
                2.0
                * pi
                * np.trapezoid(d2N * np.sin(angles_rad)[:, None], angles_rad, axis=0)
            )

    order_a = np.argsort(angles_rad)
    order_f = np.argsort(frequencies)
    return RadialSpectrumData(
        angles_rad=angles_rad[order_a],
        frequencies=frequencies[order_f],
        d2N_domega_dOmega=d2N[np.ix_(order_a, order_f)],
        dN_domega=dN[order_f],
        omega_ref=omega_ref,
        theta_star=theta_star,
        wavelength_label=wavelength_label,
    )


def load_radial_spectrum_from_run(
    run_dir: Path,
    *,
    reference_frequency: float | None = None,
    theta_star: float | None = None,
    theta_star_mode: ThetaStarMode = "paraxial",
    radial_mode: RadialMode = "slice",
    azimuth_deg: float = 0.0,
    label_override: str | None = None,
) -> RadialSpectrumData:
    """Loads radially and spectrally resolved photon spectrum data from ``run_dir``."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: '{run_dir}'")

    cfg_path = run_dir / "configuration.json"
    cfg = load_json(cfg_path) if cfg_path.is_file() else {}

    omega_ref = _resolve_radial_reference_frequency(cfg, reference_frequency)
    resolved_theta_star = _resolve_radial_theta_star(
        cfg, omega_ref, theta_star, theta_star_mode
    )

    if label_override is not None:
        wavelength_label = label_override
    elif (
        isinstance(cfg.get("laser_parameters"), dict)
        and "wavelength" in cfg["laser_parameters"]
    ):
        wavelength_label = _format_wavelength_label(
            float(cfg["laser_parameters"]["wavelength"])
        )
    else:
        wavelength_label = run_dir.name

    npz_path = run_dir / "radial_spectrum.npz"
    if npz_path.is_file():
        return _load_from_radial_npz(
            npz_path, cfg, omega_ref, resolved_theta_star, wavelength_label
        )

    mf_e_path = run_dir / "detector_electric_field_multifreq.npy"
    coords_path = run_dir / "detector_local_coords.npy"
    if mf_e_path.is_file() and coords_path.is_file():
        local_coords_2d = np.asarray(np.load(coords_path), dtype=np.float64)
        det_params = detector_parameters_from_config(cfg, local_coords_2d)

        E_mf = np.asarray(np.load(mf_e_path))
        if E_mf.ndim == 3:
            E_mf = det_params.reshape_to_grid(E_mf)
        if E_mf.ndim != 4 or E_mf.shape[:2] != local_coords_2d.shape[:2]:
            raise ValueError(
                f"Expected detector_electric_field_multifreq shape (*{local_coords_2d.shape[:2]}, N_freq, 3), "
                f"got {E_mf.shape}"
            )

        mf_b_path = run_dir / "detector_magnetic_field_multifreq.npy"
        B_mf = None
        if mf_b_path.is_file():
            B_mf = np.asarray(np.load(mf_b_path))
            if B_mf.ndim == 3:
                B_mf = det_params.reshape_to_grid(B_mf)

        num_freq = E_mf.shape[2]
        frequencies = _find_matching_frequency_file(run_dir, num_freq)

        weights_path = run_dir / "detector_area_weights.npy"
        area_weights = (
            np.asarray(np.load(weights_path), dtype=np.float64)
            if weights_path.is_file()
            else infer_detector_area_weights(local_coords_2d, det_params)
        )
        assert area_weights is not None

        d2U_domega_dA, d2N_grid = _compute_flux_to_photon_solid_angle(
            E_mf,
            B_mf,
            local_coords_2d,
            frequencies,
            theta_re_rad=float(cfg.get("theta_re_rad", 0.0)),
        )
        dN_domega = (
            np.sum(d2U_domega_dA * area_weights[:, :, None], axis=(0, 1)) / frequencies
        )

        angles_rad, d2N_radial = _extract_radial_line_from_grid(
            d2N_grid,
            local_coords_2d,
            det_params,
            radial_mode=radial_mode,
            azimuth_deg=azimuth_deg,
        )
        order_a = np.argsort(angles_rad)
        order_f = np.argsort(frequencies)
        return RadialSpectrumData(
            angles_rad=angles_rad[order_a],
            frequencies=frequencies[order_f],
            d2N_domega_dOmega=d2N_radial[np.ix_(order_a, order_f)],
            dN_domega=dN_domega[order_f],
            omega_ref=omega_ref,
            theta_star=resolved_theta_star,
            wavelength_label=wavelength_label,
        )

    existing = sorted(p.name for p in run_dir.glob("*.np*"))
    raise FileNotFoundError(
        f"Run directory '{run_dir}' does not contain 2D (angle, frequency) spectrum data "
        f"('radial_spectrum.npz' or 'detector_electric_field_multifreq.npy'). "
        f"Found array files: {existing}"
    )


def _maybe_save_radial_spectrum_plot(
    run_dir: Path,
    out_dir: Path,
    style: PlotStyle,
    *,
    include_radial_spectrum: bool,
) -> Path | None:
    if not include_radial_spectrum:
        return None
    radial_data = load_radial_spectrum_from_run(run_dir)
    fig = plot_radial_spectrum_panels(
        [RadialSpectrumPanel(primary=radial_data)],
        style=style,
    )
    stem = out_dir / "radial_spectrum"
    save_figure(fig, stem, formats=style.formats)
    return stem


def plot_flying_mirror_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
    include_radial_spectrum: bool = False,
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
            energy_label = (
                f"\\lambda_1={reflected_wavelength_um:.3f}\\,\\mu\\mathrm{{m}}"
            )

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

    radial_stem = _maybe_save_radial_spectrum_plot(
        run_dir,
        out_dir,
        resolved_style,
        include_radial_spectrum=include_radial_spectrum,
    )
    if radial_stem is not None:
        generated.append(radial_stem)

    if not generated:
        raise FileNotFoundError(f"No plottable simulation data found in '{run_dir}'.")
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
    beta = (
        float(cfg["beta"]) if "beta" in cfg else float(np.sqrt(1.0 - 1.0 / (gamma**2)))
    )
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
        fig,
        out_dir / "extended_oam_vector_configuration",
        formats=resolved_style.formats,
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
    include_radial_spectrum: bool = False,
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

    radial_stem = _maybe_save_radial_spectrum_plot(
        run_dir,
        out_dir,
        resolved_style,
        include_radial_spectrum=include_radial_spectrum,
    )
    if radial_stem is not None:
        generated.append(radial_stem)

    if not generated:
        raise FileNotFoundError(f"No plottable simulation data found in '{run_dir}'.")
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
        assert isinstance(det_pos_2d, np.ndarray)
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
        raise FileNotFoundError(f"No plottable simulation data found in '{run_dir}'.")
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
        raise FileNotFoundError(f"No plottable simulation data found in '{run_dir}'.")
    return generated


def plot_effective_intensity_run(
    run_dir: Path,
    output_dir: Path | None = None,
    style: PlotStyle | None = None,
    *,
    num_bins: int = 60,
) -> list[Path]:
    """Generates incoming laser profile and electron intensity distribution plots
    from a saved ``effective_laser_intensity`` run directory.
    """
    resolved_style = _resolve_style(style)
    out_dir = _resolve_out_dir(run_dir, output_dir)
    summary = load_json(run_dir / "effective_intensity_summary.json")

    is_lg = summary["beam_type"] == "laguerre-gauss"
    mode_label = (
        f"LG(p={summary['radial_index']}, l={summary['azimuthal_index']})"
        if is_lg
        else "Gaussian"
    )
    sampled = summary["sampled_stats"]

    with np.load(run_dir / "effective_intensity_data.npz") as arrays:
        plot_data = EffectiveIntensityPlotData(
            mode_label=mode_label,
            waist_radius=float(summary["waist_radius_au"]),
            beam_radius_at_z=float(summary["beam_radius_at_z_au"]),
            disk_radius=float(summary["disk_radius_au"]),
            z_over_zr=float(summary["z_position_zr"]),
            a_0=float(summary["a_0"]),
            peak_a_rms=float(summary["peak_a_rms"]),
            peak_intensity_w_cm2=float(summary["peak_intensity_w_cm2"]),
            num_electrons=int(summary["num_electrons"]),
            sampling_method=str(summary["sampling_method"]),
            grid_x=np.asarray(arrays["grid_x"]),
            grid_y=np.asarray(arrays["grid_y"]),
            grid_intensity_rel=np.asarray(arrays["grid_intensity_rel"]),
            radial_r=np.asarray(arrays["radial_profile_r"]),
            radial_intensity_rel=np.asarray(arrays["radial_profile_intensity_rel"]),
            radial_a_rms=np.asarray(arrays["radial_profile_a_rms"]),
            ring_peak_radii=np.asarray(arrays["ring_peak_radii"]),
            ring_peak_intensities_rel=np.asarray(arrays["ring_peak_intensities_rel"]),
            null_radii=np.asarray(arrays["null_radii"]),
            electron_positions_3d=np.asarray(arrays["electron_positions_3d"]),
            electron_intensity_rel=np.asarray(arrays["electron_intensity_rel"]),
            electron_a_rms=np.asarray(arrays["electron_a_rms"]),
            continuum_quad_intensity_rel=np.asarray(
                arrays["continuum_quad_intensity_rel"]
            ),
            continuum_quad_a_rms=np.asarray(arrays["continuum_quad_a_rms"]),
            continuum_cdf_intensity_rel=np.asarray(
                arrays["continuum_cdf_intensity_rel"]
            ),
            continuum_cdf_prob=np.asarray(arrays["continuum_cdf_prob"]),
            mean_rel=float(sampled["mean_rel"]),
            median_rel=float(sampled["percentiles_rel"]["p50"]),
            rms_a_eff=float(sampled["rms_a_eff"]),
            frac_below_010=float(sampled["frac_below_010"]),
            frac_above_050=float(sampled["frac_above_050"]),
        )

    generated: list[Path] = []

    fig_overview = plt.figure(figsize=(12.5, 10.5), dpi=200)
    plot_effective_intensity_overview(
        fig_overview, plot_data, num_bins=num_bins, style=resolved_style
    )
    overview_stem = out_dir / "effective_laser_intensity_overview"
    save_figure(fig_overview, overview_stem, formats=resolved_style.formats)
    generated.append(overview_stem)

    fig_beam = plt.figure(figsize=(12.0, 5.0), dpi=200)
    plot_incoming_laser_profile(fig_beam, plot_data, style=resolved_style)
    beam_stem = out_dir / "laser_beam_profile"
    save_figure(fig_beam, beam_stem, formats=resolved_style.formats)
    generated.append(beam_stem)

    fig_hist = plt.figure(figsize=(15.5, 4.8), dpi=200)
    plot_electron_intensity_distribution(
        fig_hist, plot_data, num_bins=num_bins, style=resolved_style
    )
    hist_stem = out_dir / "electron_intensity_distribution"
    save_figure(fig_hist, hist_stem, formats=resolved_style.formats)
    generated.append(hist_stem)

    return generated
