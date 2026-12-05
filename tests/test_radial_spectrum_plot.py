import importlib.util
from math import pi
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import typer
from typer.testing import CliRunner

matplotlib.use("Agg")

from electrodynamics.beams import LaguerreGaussBeamParameters
from electrodynamics.constants import SPEED_OF_LIGHT
from electrodynamics.detector import (
    build_detector_grid,
    build_radial_detector_line,
    create_detector_parameters,
)
from electrodynamics.energy import compute_radial_photon_spectrum, save_radial_spectrum
from electrodynamics.plotting import (
    PlotStyle,
    RadialSpectrumPanel,
    plot_radial_spectrum_panels,
    save_figure,
)
from electrodynamics.polarization import Polarizations
from electrodynamics.run_plots import (
    load_radial_spectrum_from_run,
    plot_flying_mirror_run,
    plot_oam_transfer_run,
)
from electrodynamics.scaling import prepare_radial_spectrum_setup
from electrodynamics.serialization import save_json

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_multifreq_run(
    run_dir: Path,
    *,
    shape: str,
    wavelength_au: float,
    waist_lambda: float = 5.0,
    gamma: float = 1.0,
    l_index: int = 2,
    num_freq: int = 24,
) -> tuple[float, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    c = SPEED_OF_LIGHT
    omega_0 = (2.0 * pi * c) / wavelength_au
    doppler = (
        (1.0 + np.sqrt(1.0 - 1.0 / gamma**2)) ** 2 * (gamma**2) if gamma > 1.0 else 1.0
    )
    omega_1 = omega_0 * doppler
    lambda_1 = (2.0 * pi * c) / omega_1
    waist = waist_lambda * wavelength_au
    theta_star = lambda_1 / (pi * waist)

    det_distance = 5000.0 * wavelength_au
    w_1_det = theta_star * det_distance
    det_params = create_detector_parameters(
        shape,  # type: ignore[arg-type]
        span=7.0 * w_1_det,
        grid_size=24,
        num_radial=24,
        num_azimuthal=16,
    )
    grid = build_detector_grid(det_params, distance=det_distance, direction=-1)
    freqs = np.linspace(0.95 * omega_1, 1.05 * omega_1, num_freq)

    x = grid.local_coords_2d[..., 0]
    y = grid.local_coords_2d[..., 1]
    z = grid.local_coords_2d[..., 2]
    r = np.sqrt(x**2 + y**2 + z**2)
    rho = np.hypot(x, y)
    phi = np.arctan2(y, x)
    theta = np.arctan2(rho, np.abs(z))
    u = theta / theta_star

    spatial_amp = (u ** abs(l_index)) * np.exp(-(u**2)) * np.exp(1j * l_index * phi)
    sigma_w = 0.015 * omega_1
    spec_env = np.exp(-0.5 * ((freqs - omega_1) / sigma_w) ** 2)

    E_scalar = (spatial_amp[:, :, None] * spec_env[None, None, :]) / r[:, :, None]
    E_mf = np.stack(
        (
            E_scalar / np.sqrt(2.0),
            1j * E_scalar / np.sqrt(2.0),
            np.zeros_like(E_scalar),
        ),
        axis=-1,
    )

    cfg = {
        "laser_parameters": {
            "frequency": omega_0,
            "wavelength": wavelength_au,
            "waist_radius": waist,
            "radial_index": 0,
            "azimuthal_index": l_index,
        },
        "gamma": gamma,
        "theta_re_rad": 0.0,
        "doppler_factor": doppler,
        "reflected_frequency_au": omega_1,
        "detector_shape": shape,
        "detector_parameters": det_params,
    }
    save_json(run_dir / "configuration.json", cfg)
    np.save(run_dir / "detector_local_coords.npy", grid.local_coords_2d)
    np.save(run_dir / "detector_area_weights.npy", grid.area_weights_2d)
    np.save(run_dir / "detector_multifreq_frequencies.npy", freqs)
    np.save(run_dir / "detector_electric_field_multifreq.npy", E_mf)
    return omega_1, theta_star


def _write_synthetic_radial_npz_run(
    run_dir: Path,
    *,
    wavelength_au: float,
    omega_center_mult: float = 1.0,
    omega_span: tuple[float, float] = (0.95, 1.05),
    theta_max_star: float = 3.5,
    fringe_tilt: float = 0.0,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    c = SPEED_OF_LIGHT
    omega_0 = (2.0 * pi * c) / wavelength_au
    omega_1 = omega_0
    waist = 5.0 * wavelength_au
    theta_star = wavelength_au / (pi * waist)

    angles = np.linspace(0.0, theta_max_star * theta_star, 64)
    freqs = np.linspace(omega_span[0] * omega_1, omega_span[1] * omega_1, 96)
    u = (angles / theta_star)[:, None]
    w = (freqs / omega_1)[None, :]

    envelope = (u**4) * np.exp(-2.0 * (u / (1.0 + 0.35 * fringe_tilt)) ** 2)
    spectral = np.exp(
        -0.5 * ((w - omega_center_mult - 0.015 * fringe_tilt * u) / 0.025) ** 2
    )
    if fringe_tilt > 0.0:
        spectral = spectral * (
            0.55 + 0.45 * np.cos(28.0 * (w - 0.02 * fringe_tilt * u))
        )
    d2n = envelope * spectral + 1e-12

    save_json(
        run_dir / "configuration.json",
        {
            "laser_parameters": {
                "frequency": omega_0,
                "wavelength": wavelength_au,
                "amplitude": 0.1 * c * omega_0,
                "waist_radius": waist,
                "radial_index": 0,
                "azimuthal_index": 2,
            },
            "gamma": 1.0,
            "electrons_initial_gamma": 1.0,
            "incidence_angle_deg": 0.0,
            "theta_re_rad": 0.0,
            "doppler_factor": 1.0,
            "reflected_frequency_au": omega_1,
            "central_frequency_au": omega_1,
            "radial_spectrum_omega_1_au": omega_1,
            "radial_spectrum_theta_star_rad": theta_star,
        },
    )
    np.savez(
        run_dir / "radial_spectrum.npz",
        frequencies=freqs,
        angles_rad=angles,
        d2N_domega_dOmega=d2n,
        omega_1=np.float64(omega_1),
        theta_star=np.float64(theta_star),
    )


def test_load_multifreq_disk_and_rect_runs(tmp_path: Path):
    wl_800nm = 15105.659329029155

    disk_dir = tmp_path / "disk_run"
    omega_1, theta_star = _write_synthetic_multifreq_run(
        disk_dir, shape="disk", wavelength_au=wl_800nm
    )
    disk_data = load_radial_spectrum_from_run(disk_dir)
    assert np.isclose(disk_data.omega_ref, omega_1)
    assert np.isclose(disk_data.theta_star, theta_star)
    assert disk_data.d2N_domega_dOmega.shape == (24, 24)
    assert disk_data.dN_domega.shape == (24,)
    assert disk_data.wavelength_label == "$800\\,\\mathrm{nm}$"

    mid_f = len(disk_data.frequencies) // 2
    peak_theta_over_star = (
        disk_data.angles_rad[np.argmax(disk_data.d2N_domega_dOmega[:, mid_f])]
        / theta_star
    )
    assert np.isclose(peak_theta_over_star, 1.0, atol=0.15)

    rect_dir = tmp_path / "rect_run"
    _write_synthetic_multifreq_run(rect_dir, shape="rect", wavelength_au=wl_800nm)
    rect_data = load_radial_spectrum_from_run(rect_dir, radial_mode="azimuthal-average")
    assert rect_data.d2N_domega_dOmega.shape[1] == 24
    assert np.all(np.isfinite(rect_data.d2N_domega_dOmega))
    assert np.all(rect_data.dN_domega > 0.0)


def test_plot_radial_spectrum_panels_with_comparison(tmp_path: Path):
    wl_10um = 15105.659329029155 * (10000.0 / 800.0)
    wl_800nm = 15105.659329029155

    p_a = tmp_path / "panel_a"
    p_b = tmp_path / "panel_b"
    c_a = tmp_path / "cmp_a"
    c_b = tmp_path / "cmp_b"

    _write_synthetic_radial_npz_run(p_a, wavelength_au=wl_10um)
    _write_synthetic_radial_npz_run(c_a, wavelength_au=wl_800nm)
    _write_synthetic_radial_npz_run(
        p_b,
        wavelength_au=wl_10um,
        omega_center_mult=1.32,
        omega_span=(1.08, 1.60),
        theta_max_star=13.0,
        fringe_tilt=1.0,
    )
    _write_synthetic_radial_npz_run(
        c_b,
        wavelength_au=wl_800nm,
        omega_center_mult=1.32,
        omega_span=(1.08, 1.60),
        theta_max_star=13.0,
        fringe_tilt=1.0,
    )

    panels = [
        RadialSpectrumPanel(
            primary=load_radial_spectrum_from_run(p_a),
            comparison=load_radial_spectrum_from_run(c_a),
            panel_label="(a)",
        ),
        RadialSpectrumPanel(
            primary=load_radial_spectrum_from_run(p_b),
            comparison=load_radial_spectrum_from_run(c_b),
            panel_label="(b)",
        ),
    ]
    fig = plot_radial_spectrum_panels(panels, style=PlotStyle(formats=("png",)))
    out_stem = tmp_path / "radial_panels"
    save_figure(fig, out_stem, formats=("png",))
    assert (tmp_path / "radial_panels.png").is_file()


def test_missing_multifreq_data_raises_clear_error(tmp_path: Path):
    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    save_json(
        incomplete_dir / "configuration.json",
        {
            "laser_parameters": {
                "frequency": 0.057,
                "wavelength": 15105.66,
                "waist_radius": 94410.37,
            }
        },
    )
    np.save(
        incomplete_dir / "detector_electric_field.npy",
        np.zeros((4, 4, 3), dtype=np.complex128),
    )

    with pytest.raises(FileNotFoundError, match="radial_spectrum.npz"):
        load_radial_spectrum_from_run(incomplete_dir)


def test_radial_spectrum_setup_and_save_roundtrip(tmp_path: Path):
    c = SPEED_OF_LIGHT
    omega_0 = 0.057
    wavelength_0 = (2.0 * pi * c) / omega_0
    waist = 10.0 * wavelength_0
    a_0 = 1.0
    gamma = 2.0

    beam = LaguerreGaussBeamParameters(
        frequency=omega_0,
        wavelength=wavelength_0,
        amplitude=a_0 * c * omega_0,
        polarization=Polarizations.RIGHT_CIRCULAR.value,
        waist_radius=waist,
        radial_index=0,
        azimuthal_index=2,
    )
    default_freqs = np.linspace(0.5, 1.5, 16)
    setup = prepare_radial_spectrum_setup(
        beam,
        gamma=gamma,
        detector_distance=5000.0 * wavelength_0,
        default_max_radius=200.0 * wavelength_0,
        default_frequencies=default_freqs,
        enabled=True,
        num_angles=32,
        max_angle_theta_star=4.0,
        num_frequencies=24,
        min_omega_ratio=0.8,
        max_omega_ratio=1.6,
        azimuth_deg=30.0,
    )

    k1_ref = setup.omega_1 / c
    assert np.isclose(setup.theta_star, 2.0 / (k1_ref * waist))
    assert setup.radial_line is not None
    assert setup.lab_positions.shape == (32, 3)
    assert setup.frequencies.shape == (24,)
    assert np.isclose(setup.frequencies[0], 0.8 * setup.omega_1)
    assert np.isclose(setup.frequencies[-1], 1.6 * setup.omega_1)
    assert np.isclose(setup.radial_line.angles_rad[-1], 4.0 * setup.theta_star)

    r = np.linalg.vector_norm(setup.radial_line.local_coords, axis=-1)[:, None]
    u = (setup.radial_line.angles_rad / setup.theta_star)[:, None]
    amp = ((u**2) * np.exp(-(u**2))) / r
    w = setup.frequencies[None, :] / setup.omega_1
    amp = amp * np.exp(-0.5 * ((w - 1.0) / 0.1) ** 2)
    E_local = np.stack((amp, np.zeros_like(amp), np.zeros_like(amp)), axis=-1).astype(
        np.complex128
    )
    B_local = np.stack((np.zeros_like(amp), -amp, np.zeros_like(amp)), axis=-1).astype(
        np.complex128
    )

    result = compute_radial_photon_spectrum(
        E_local,
        B_local,
        setup.radial_line,
        setup.frequencies,
        omega_1=setup.omega_1,
        theta_star=setup.theta_star,
        reflection_angle=0.0,
    )
    assert result.d2N_domega_dOmega.shape == (32, 24)
    assert result.dN_domega.shape == (24,)
    assert np.all(result.dN_domega > 0.0)

    run_dir = tmp_path / "saved_run"
    run_dir.mkdir()
    save_json(
        run_dir / "configuration.json",
        {"laser_parameters": beam, "reflected_frequency_au": setup.omega_1},
    )
    save_radial_spectrum(run_dir / "radial_spectrum.npz", result)

    loaded = load_radial_spectrum_from_run(run_dir)
    assert np.allclose(loaded.d2N_domega_dOmega, result.d2N_domega_dOmega)
    assert np.allclose(loaded.dN_domega, result.dN_domega)
    assert np.isclose(loaded.omega_ref, setup.omega_1)
    assert np.isclose(loaded.theta_star, setup.theta_star)


def test_radial_detector_line_oblique():
    line = build_radial_detector_line(
        max_radius=100.0,
        distance=1000.0,
        num_angles=11,
        reflection_angle=0.25,
        azimuth_rad=0.0,
        direction=-1,
    )
    assert line.radii.shape == (11,)
    assert np.isclose(line.angles_rad[0], 0.0)
    assert np.isclose(line.angles_rad[-1], np.arctan2(100.0, 1000.0))
    assert np.allclose(
        line.lab_positions[0],
        [1000.0 * np.sin(0.25), 0.0, -1000.0 * np.cos(0.25)],
    )


@pytest.mark.parametrize(
    ("script_name", "plot_fn"),
    [
        ("flying_mirror_reflection.py", plot_flying_mirror_run),
        ("oam_transfer_study.py", plot_oam_transfer_run),
    ],
)
def test_scripts_plot_only_with_save_radial_spectrum(
    tmp_path: Path, script_name: str, plot_fn
):
    wl_800nm = 15105.659329029155
    run_dir = tmp_path / f"run_{script_name}"
    _write_synthetic_radial_npz_run(run_dir, wavelength_au=wl_800nm)

    # Direct run_plots call with include_radial_spectrum=True
    out_direct = tmp_path / f"out_direct_{script_name}"
    generated = plot_fn(
        run_dir,
        output_dir=out_direct,
        style=PlotStyle(formats=("png",)),
        include_radial_spectrum=True,
    )
    assert (out_direct / "radial_spectrum.png").is_file()
    assert out_direct / "radial_spectrum" in generated

    # CLI --plot-only --save-radial-spectrum
    out_cli = tmp_path / f"out_cli_{script_name}"
    mod = _load_script(script_name)
    app = typer.Typer()
    app.command()(mod.main)
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "--plot-only",
            "--save-radial-spectrum",
            "--run-dir",
            str(run_dir),
            "--plot-output-dir",
            str(out_cli),
            "--plot-formats",
            "png",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_cli / "radial_spectrum.png").is_file()
