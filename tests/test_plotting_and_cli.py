"""Tests for plotting primitives, radial spectrum panels, configs, overrides, and CLIs."""

import importlib.util
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import typer
from typer.testing import CliRunner

from electrodynamics.analysis import (
    analyze_disk_effective_intensity,
    compute_detector_oam_spectral_density,
    compute_oam_tilt_angle_chen,
    compute_radial_photon_spectrum,
    prepare_radial_spectrum_setup,
    save_radial_spectrum,
)
from electrodynamics.cli import app as edsim_app
from electrodynamics.cli import apply_overrides, load_config_module
from electrodynamics.constants import DEFAULT_LASER_FREQUENCY, SPEED_OF_LIGHT
from electrodynamics.detectors import (
    DiskDetector,
    FixedPlacement,
    RadialLineDetector,
    RectDetector,
)
from electrodynamics.dynamics import (
    LabTimeRK4,
    compute_relativistic_reflection_parameters,
)
from electrodynamics.engine import (
    Detector2D,
    DetectorMultifreq,
    LaserUnits,
    SimulationConfig,
    TimeGrid,
)
from electrodynamics.io import RunStore
from electrodynamics.optics import ConstantEnvelope, LaserPulse
from electrodynamics.plotting import (
    EffectiveIntensityPlotData,
    PlotStyle,
    RadialSpectrumPanel,
    build_plot_style,
    load_radial_spectrum_from_run,
    parse_plot_formats,
    plot_angular_momentum_distribution,
    plot_cone_radial_cross_section,
    plot_detector_field_map,
    plot_detector_oam_density,
    plot_detector_placement_nomogram,
    plot_detector_radiation_and_oam,
    plot_detector_transverse_oam_density,
    plot_detector_vortex_phase,
    plot_effective_intensity_overview,
    plot_electron_intensity_distribution,
    plot_final_momentum_distribution,
    plot_incoming_laser_profile,
    plot_oam_noncollinearity_tilt_curves,
    plot_oam_noncollinearity_vector_diagram,
    plot_radial_spectrum_panels,
    plot_radiation_scaling_sweep,
    plot_run,
    plot_scattered_radiation_spectrum,
    save_figure,
)
from electrodynamics.targets import AtRest, SingleElectronGeometry, Target
from tests.helpers import eval_orthonormal_lg_mode, make_lg_beam

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plot_style_and_detector_toggles() -> None:
    assert PlotStyle().formats == ("pdf",)
    assert build_plot_style().formats == ("pdf",)
    assert parse_plot_formats(" .PNG , PDF ") == ("png", "pdf")
    with pytest.raises(ValueError):
        parse_plot_formats(" , ")
    style = build_plot_style(titles=False, grid=False, formats="png")
    assert not style.show_titles and not style.show_grid and style.formats == ("png",)

    clean_style = PlotStyle(
        show_titles=False,
        show_axis_labels=False,
        show_colorbar=False,
        show_grid=False,
        show_legend=False,
        show_ticks=False,
    )
    for shape in ("rect", "disk"):
        geom = (
            RectDetector(width=20.0, height=20.0, grid_size_x=16, grid_size_y=16)
            if shape == "rect"
            else DiskDetector(
                radius=12.0,
                num_radial=12,
                num_azimuthal=16,
                radial_sampling="gauss-legendre",
            )
        )
        grid = geom.build_grid(distance=200.0, direction=-1)
        u = eval_orthonormal_lg_mode(
            grid.local_coords_2d[..., 0],
            grid.local_coords_2d[..., 1],
            waist=3.0,
            p=0,
            l=1,
        )
        field = np.zeros((*grid.grid_shape, 3), dtype=np.complex128)
        field[..., 0] = u
        dL_z = compute_detector_oam_spectral_density(grid, field, omega=0.5)

        fig_full = plt.figure()
        plot_detector_field_map(
            fig_full,
            np.real(field[:, :, 0]),
            extent=(-5.0, 5.0, -5.0, 5.0),
            title="$E_x$",
            local_coords_2d=grid.local_coords_2d if shape == "disk" else None,
            scale=4.0,
            disk_radius=geom.radius if isinstance(geom, DiskDetector) else None,
            style=PlotStyle(),
        )
        assert len(fig_full.axes) == 2
        plt.close(fig_full)

        fig_clean = plt.figure()
        plot_detector_radiation_and_oam(
            fig_clean,
            grid.local_coords_2d,
            field,
            dL_z,
            laser_wavelength=10.0,
            area_weights=grid.area_weights_2d,
            detector_parameters=geom,
            style=clean_style,
        )
        assert len(fig_clean.axes) == 3
        assert all(ax.get_title() == "" for ax in fig_clean.axes)
        plt.close(fig_clean)

        fig_oam = plt.figure()
        plot_detector_oam_density(
            fig_oam,
            grid.local_coords_2d,
            dL_z,
            10.0,
            detector_parameters=geom,
            style=clean_style,
        )
        assert len(fig_oam.axes) == 1
        plt.close(fig_oam)

        fig_phase = plt.figure()
        plot_detector_vortex_phase(
            fig_phase,
            grid.local_coords_2d,
            field,
            10.0,
            wave_number=0.1,
            detector_parameters=geom,
            style=clean_style,
        )
        assert len(fig_phase.axes) == 1
        plt.close(fig_phase)

        fig_stov = plt.figure()
        plot_detector_transverse_oam_density(
            fig_stov,
            grid.local_coords_2d,
            dL_z,
            0.25,
            10.0,
            detector_parameters=geom,
            style=clean_style,
        )
        assert len(fig_stov.axes) == 1
        plt.close(fig_stov)


def test_noncollinearity_scaling_and_effective_intensity_plots_smoke(
    tmp_path: Path,
) -> None:
    gamma = 2.0
    theta_in_deg = 30.0
    theta_in = math.radians(theta_in_deg)
    beta = math.sqrt(1.0 - 1.0 / (gamma**2))
    _, theta_re, _, phi = compute_relativistic_reflection_parameters(gamma, theta_in)
    _, _, theta_tilt, _, _ = compute_oam_tilt_angle_chen(gamma, theta_in)

    for st in (
        PlotStyle(),
        PlotStyle(show_titles=False, show_axis_labels=False, show_legend=False),
    ):
        fig_vec = plt.figure()
        plot_oam_noncollinearity_vector_diagram(
            fig_vec,
            beta,
            gamma,
            theta_in_deg,
            theta_in,
            theta_re,
            phi,
            theta_tilt,
            style=st,
        )
        plt.close(fig_vec)

        fig_curve = plt.figure()
        plot_oam_noncollinearity_tilt_curves(
            fig_curve, beta, gamma, theta_in_deg, phi, theta_tilt, style=st
        )
        plt.close(fig_curve)

    fig_spec = plt.figure()
    plot_scattered_radiation_spectrum(
        fig_spec,
        0.057,
        np.linspace(0.04, 0.08, 16),
        np.ones((16, 3), dtype=np.complex128),
    )
    plt.close(fig_spec)

    pos = np.random.default_rng(0).normal(size=(32, 3))
    vals = np.linspace(-1.0, 1.0, 32)
    for fn in (plot_final_momentum_distribution, plot_angular_momentum_distribution):
        fig = plt.figure()
        fn(fig, pos, 2.0, vals)
        plt.close(fig)

    x = np.array([1.5, 2.0, 3.0, 4.0])
    ang = np.linspace(0.0, 10.0, 32)
    inten = np.exp(-0.2 * np.square(ang))
    cdf = 1.0 - np.exp(-0.2 * np.square(ang))
    for fn in (
        lambda f: plot_radiation_scaling_sweep(
            f,
            x,
            {"theta_90": 10.0 / (x**2)},
            paraxial_series={"theta_90": 10.0 / (x**2)},
        ),
        lambda f: plot_cone_radial_cross_section(
            f,
            ang,
            inten,
            cdf,
            paraxial_angles_mrad=ang,
            paraxial_intensity=inten,
            paraxial_cdf=cdf,
        ),
        lambda f: plot_detector_placement_nomogram(
            f,
            np.array([1.5, 2.0]),
            np.array([3.0, 5.0]),
            np.ones((2, 2)),
            np.ones((2, 2)),
        ),
    ):
        fig = plt.figure()
        fn(fig)
        plt.close(fig)

    beam = make_lg_beam(p=1, l=1, a_0=0.1, waist_lambda=15.0)
    eff = analyze_disk_effective_intensity(
        beam,
        disk_radius=2.2 * beam.waist_radius,
        a_0=0.1,
        num_electrons=512,
        sampling_method="polar-grid",
        grid_size=24,
    )
    plot_data = EffectiveIntensityPlotData(
        mode_label="LG(p=1, l=1)",
        waist_radius=eff.waist_radius,
        beam_radius_at_z=eff.beam_radius_at_z,
        disk_radius=eff.disk_radius,
        z_over_zr=0.0,
        a_0=eff.a_0,
        peak_a_rms=eff.peak_a_rms,
        peak_intensity_w_cm2=eff.peak_intensity_w_cm2,
        num_electrons=eff.num_electrons,
        sampling_method=eff.sampling_method,
        grid_x=eff.grid_x,
        grid_y=eff.grid_y,
        grid_intensity_rel=eff.grid_intensity_rel,
        radial_r=eff.radial_profile_r,
        radial_intensity_rel=eff.radial_profile_intensity_rel,
        radial_a_rms=eff.radial_profile_a_rms,
        ring_peak_radii=eff.ring_peak_radii,
        ring_peak_intensities_rel=eff.ring_peak_intensities_rel,
        null_radii=eff.null_radii,
        electron_positions_3d=eff.electron_positions_3d,
        electron_intensity_rel=eff.electron_intensity_rel,
        electron_a_rms=eff.electron_a_rms,
        continuum_quad_intensity_rel=eff.continuum_quad_intensity_rel,
        continuum_quad_a_rms=eff.continuum_quad_a_rms,
        continuum_cdf_intensity_rel=eff.continuum_cdf_intensity_rel,
        continuum_cdf_prob=eff.continuum_cdf_prob,
        mean_rel=eff.mean_rel,
        median_rel=eff.percentiles_rel["p50"],
        rms_a_eff=eff.rms_a_eff,
        frac_below_010=eff.frac_below_010,
        frac_above_050=eff.frac_above_050,
    )
    for fn in (
        plot_effective_intensity_overview,
        plot_incoming_laser_profile,
        plot_electron_intensity_distribution,
    ):
        fig = plt.figure()
        fn(fig, plot_data, style=PlotStyle(formats=("png",)))
        plt.close(fig)


def test_radial_spectrum_runstore_and_panels(tmp_path: Path) -> None:
    u = LaserUnits.ti_sapphire()
    beam = make_lg_beam(p=0, l=1, a_0=0.05, waist_lambda=5.0, omega=u.omega_0)
    setup = prepare_radial_spectrum_setup(
        beam,
        gamma=2.0,
        detector_distance=5000.0 * u.lambda_0,
        default_max_radius=200.0 * u.lambda_0,
        default_frequencies=np.linspace(0.7, 1.3, 16) * u.omega_0 * 13.0,
        enabled=True,
        num_angles=24,
        num_frequencies=16,
    )
    assert setup.enabled and setup.radial_line is not None
    angles = setup.radial_line.angles_rad[:, None] / setup.theta_star
    freqs = setup.frequencies[None, :] / setup.omega_1
    amp = np.exp(-0.5 * ((angles - 1.0) / 0.5) ** 2 - 0.5 * ((freqs - 1.0) / 0.15) ** 2)
    E_lab = np.stack((amp, np.zeros_like(amp), np.zeros_like(amp)), axis=-1).astype(
        np.complex128
    )
    B_lab = np.stack((np.zeros_like(amp), -amp, np.zeros_like(amp)), axis=-1).astype(
        np.complex128
    )

    result = compute_radial_photon_spectrum(
        E_lab,
        B_lab,
        setup.radial_line,
        setup.frequencies,
        omega_1=setup.omega_1,
        theta_star=setup.theta_star,
    )
    assert result.d2N_domega_dOmega.shape == (24, 16)
    assert result.dN_domega.shape == (16,)

    # Store as RunStore v2 and reload
    det_geom = DiskDetector(radius=200.0 * u.lambda_0, num_radial=12, num_azimuthal=16)
    cfg = SimulationConfig(
        name="radial_test",
        fields=LaserPulse(beam=beam, envelope=ConstantEnvelope()),
        target=Target(geometry=SingleElectronGeometry(), momentum=AtRest()),
        stepper=LabTimeRK4(),
        time=TimeGrid(0.0, u.T_0, u.T_0 / 10),
        observables=(
            Detector2D(placement=FixedPlacement(det_geom, 5000.0 * u.lambda_0)),
        ),
    )
    resolved_cfg, ctx = cfg.resolve()

    run_dir = tmp_path / "runstore_rad"
    store = RunStore(root=run_dir)
    store.ensure_dirs()
    store.save_config(
        {
            "schema_version": 2,
            "config": resolved_cfg,
            "kinematics": ctx.kinematics,
            "metadata": {},
        }
    )
    save_radial_spectrum(store.observable_path("radial_spectrum"), result)

    loaded = load_radial_spectrum_from_run(run_dir)
    assert np.allclose(loaded.d2N_domega_dOmega, result.d2N_domega_dOmega)
    assert np.allclose(loaded.dN_domega, result.dN_domega)

    # Also test RunStore with detector_multifreq fallback (no radial_spectrum.npz)
    mf_dir = tmp_path / "runstore_mf"
    mf_store = RunStore(root=mf_dir)
    mf_store.ensure_dirs()
    mf_store.save_config(
        {
            "schema_version": 2,
            "config": resolved_cfg,
            "kinematics": ctx.kinematics,
            "metadata": {},
        }
    )
    grid_mf = det_geom.build_grid(distance=5000.0 * u.lambda_0, direction=-1)
    freqs_mf = np.linspace(0.8, 1.2, 8) * u.omega_0 * 13.0
    E_mf = np.ones((*det_geom.grid_shape, len(freqs_mf), 3), dtype=np.complex128)
    mf_store.save_observable(
        "detector_multifreq",
        frequencies=freqs_mf,
        local_coords_2d=grid_mf.local_coords_2d,
        area_weights_2d=grid_mf.area_weights_2d,
        electric_field=E_mf,
        magnetic_field=E_mf,
    )
    loaded_mf = load_radial_spectrum_from_run(mf_dir, radial_mode="azimuthal-average")
    assert loaded_mf.d2N_domega_dOmega.shape == (12, 8)
    assert np.all(np.isfinite(loaded_mf.d2N_domega_dOmega))

    fig = plot_radial_spectrum_panels(
        [RadialSpectrumPanel(primary=loaded, comparison=loaded, panel_label="(a)")],
        style=PlotStyle(formats=("png",)),
    )
    save_figure(fig, tmp_path / "panels", formats=("png",))
    assert (tmp_path / "panels.png").is_file()

    # Fallback error on missing data
    bad_dir = tmp_path / "incomplete"
    bad_store = RunStore(root=bad_dir)
    bad_store.ensure_dirs()
    bad_store.save_config(
        {
            "schema_version": 2,
            "config": resolved_cfg,
            "kinematics": ctx.kinematics,
            "metadata": {},
        }
    )
    with pytest.raises(FileNotFoundError, match="radial_spectrum"):
        load_radial_spectrum_from_run(bad_dir)

    # Oblique radial line check
    line = RadialLineDetector(
        max_radius=100.0, num_angles=11, azimuth_rad=0.0
    ).build_line(distance=1000.0, reflection_angle=0.25, direction=-1)
    assert np.allclose(
        line.lab_positions[0], [1000.0 * np.sin(0.25), 0.0, -1000.0 * np.cos(0.25)]
    )


def test_all_presets_and_overrides() -> None:
    presets = sorted((REPO_ROOT / "configs").glob("*.py"))
    assert len(presets) == 7
    for preset in presets:
        cfg = load_config_module(preset)
        resolved, ctx = cfg.resolve()
        assert resolved.time.num_steps >= 1
        assert ctx.kinematics.laser_frequency_au == pytest.approx(
            DEFAULT_LASER_FREQUENCY
        )

    fm_cfg = load_config_module(REPO_ROOT / "configs" / "flying_mirror_chen2022.py")
    overridden = apply_overrides(
        fm_cfg,
        [
            "target.num_particles=32",
            "run.batch_size=16",
            "fields.beam.amplitude=0.02",
            "observables[0].placement.grid_size=8",
            "time.end_time=50.0",
        ],
    )
    assert overridden.target.geometry.num_particles == 32  # pyright: ignore[reportAttributeAccessIssue]
    assert overridden.run.batch_size == 16
    assert overridden.fields.primary_pulse().beam.amplitude == pytest.approx(0.02)
    assert overridden.observables[0].placement.grid_size == 8  # pyright: ignore[reportAttributeAccessIssue]
    assert overridden.time.end_time == pytest.approx(50.0)

    with pytest.raises(KeyError):
        apply_overrides(fm_cfg, ["target.nonexistent_field=1"])


@pytest.mark.slow
def test_edsim_cli_end_to_end(jax_config, tmp_path: Path) -> None:
    runner = CliRunner()
    config_file = REPO_ROOT / "configs" / "flying_mirror_chen2022.py"

    inspect_res = runner.invoke(edsim_app, ["inspect", str(config_file)])
    assert inspect_res.exit_code == 0, inspect_res.output
    assert "flying_mirror_chen2022" in inspect_res.output

    run_dir = tmp_path / "fm_run"
    run_res = runner.invoke(
        edsim_app,
        [
            "run",
            str(config_file),
            "--set",
            "target.geometry.num_particles=16",
            "--set",
            "run.batch_size=16",
            "--set",
            "time.end_time=20.0",
            "--set",
            "time.time_step=5.0",
            "--set",
            "observables[0].placement.grid_size=8",
            "--set",
            "observables[1].num_frequencies=4",
            "--set",
            "observables[4].num_angles=8",
            "--set",
            "observables[4].num_frequencies=8",
            "--output-dir",
            str(run_dir),
            "--formats",
            "png",
            "--extended-oam",
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "plots" / "detector_radiation_and_oam.png").is_file()
    assert (run_dir / "plots" / "extended_oam_vector_configuration.png").is_file()

    replot_dir = tmp_path / "replots"
    plot_res = runner.invoke(
        edsim_app,
        [
            "plot",
            str(run_dir),
            "--output-dir",
            str(replot_dir),
            "--style",
            "paper",
        ],
    )
    assert plot_res.exit_code == 0, plot_res.output
    assert (replot_dir / "detector_oam_density.pdf").is_file()

    analyze_res = runner.invoke(edsim_app, ["analyze", str(run_dir), "--extended-oam"])
    assert analyze_res.exit_code == 0, analyze_res.output
    assert (run_dir / "summaries" / "extended_oam.json").is_file()
    assert callable(plot_run)


@pytest.mark.slow
def test_standalone_scripts_cli_smoke(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. effective_laser_intensity.py + --plot-only
    eff_mod = _load_script_module("effective_laser_intensity.py")
    eff_app = typer.Typer()
    eff_app.command()(eff_mod.main)
    eff_dir = tmp_path / "eff_run"
    r1 = runner.invoke(
        eff_app,
        [
            "--radial-index",
            "2",
            "--azimuthal-index",
            "-2",
            "--num-electrons",
            "1024",
            "--grid-size",
            "24",
            "--output-dir",
            str(eff_dir),
            "--plot-formats",
            "png",
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert (eff_dir / "effective_intensity_summary.json").is_file()
    assert (eff_dir / "effective_laser_intensity_overview.png").is_file()

    eff_replot = tmp_path / "eff_replot"
    r2 = runner.invoke(
        eff_app,
        [
            "--plot-only",
            "--run-dir",
            str(eff_dir),
            "--plot-output-dir",
            str(eff_replot),
            "--plot-formats",
            "pdf",
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert (eff_replot / "electron_intensity_distribution.pdf").is_file()

    # 2. radiation_scaling_study.py --sweep placement + warning check + --plot-only
    scale_mod = _load_script_module("radiation_scaling_study.py")
    scale_app = typer.Typer()
    scale_app.command()(scale_mod.main)
    scale_dir = tmp_path / "scale_run"
    s1 = runner.invoke(
        scale_app,
        [
            "--sweep",
            "placement",
            "--gamma",
            "2.0",
            "--a0",
            "10.0",
            "--output-dir",
            str(scale_dir),
            "--plot-formats",
            "png",
        ],
    )
    assert s1.exit_code == 0, s1.output
    summary = json.loads((scale_dir / "placement_summary.json").read_text())
    assert summary["regime_validity"]["has_critical"] is True
    assert (scale_dir / "placement_nomogram.png").is_file()

    scale_replot = tmp_path / "scale_replot"
    s2 = runner.invoke(
        scale_app,
        [
            "--plot-only",
            "--run-dir",
            str(scale_dir),
            "--plot-output-dir",
            str(scale_replot),
            "--plot-formats",
            "pdf",
        ],
    )
    assert s2.exit_code == 0, s2.output
    assert (scale_replot / "placement_nomogram.pdf").is_file()
    _ = SPEED_OF_LIGHT, DetectorMultifreq
