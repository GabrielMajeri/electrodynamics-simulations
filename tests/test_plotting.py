import importlib.util
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import typer
from scipy.special import eval_genlaguerre
from typer.testing import CliRunner

from electrodynamics.angular_momentum import (
    compute_detector_oam_spectral_density,
    compute_oam_tilt_angle_chen,
)
from electrodynamics.constants import DEFAULT_LASER_FREQUENCY, SPEED_OF_LIGHT
from electrodynamics.detector import (
    DetectorParameters,
    DiskDetectorParameters,
    build_detector_grid,
)
from electrodynamics.fields import compute_relativistic_reflection_parameters
from electrodynamics.plotting import (
    PlotStyle,
    build_plot_style,
    parse_plot_formats,
    plot_angular_momentum_distribution,
    plot_detector_field_map,
    plot_detector_oam_density,
    plot_detector_radiation_and_oam,
    plot_detector_transverse_oam_density,
    plot_detector_vortex_phase,
    plot_final_momentum_distribution,
    plot_oam_noncollinearity_tilt_curves,
    plot_oam_noncollinearity_vector_diagram,
    plot_scattered_radiation_spectrum,
)
from electrodynamics.run_plots import (
    plot_doppler_shift_run,
    plot_extended_oam_run,
    plot_flying_mirror_run,
    plot_nanofiber_run,
    plot_oam_transfer_run,
    plot_single_electron_run,
    plot_two_stage_run,
)
from electrodynamics.serialization import (
    detector_parameters_from_config,
    resolve_existing_run_directory,
    save_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _eval_lg_mode(
    x: np.ndarray, y: np.ndarray, waist: float, p: int = 0, l: int = 1
) -> np.ndarray:
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    abs_l = abs(l)
    norm = (
        math.sqrt(2.0 * math.factorial(p) / (math.pi * math.factorial(p + abs_l)))
        / waist
    )
    xi = 2.0 * (r / waist) ** 2
    return (
        norm
        * ((math.sqrt(2.0) * r / waist) ** abs_l)
        * eval_genlaguerre(p, abs_l, xi)
        * np.exp(-(r**2) / (waist**2))
        * np.exp(1j * l * phi)
    )


def _sample_detector_data(shape: str):
    if shape == "disk":
        params = DiskDetectorParameters(
            radius=20.0,
            num_radial=16,
            num_azimuthal=24,
            radial_sampling="gauss-legendre",
        )
    else:
        params = DetectorParameters(
            width=40.0, height=40.0, grid_size_x=16, grid_size_y=16
        )
    grid = build_detector_grid(params, distance=200.0, direction=-1)
    x = grid.local_coords_2d[:, :, 0]
    y = grid.local_coords_2d[:, :, 1]
    omega = 0.057
    field = np.zeros((*grid.grid_shape, 3), dtype=np.complex128)
    field[:, :, 0] = _eval_lg_mode(x, y, waist=4.0, p=0, l=1)
    dL_z = compute_detector_oam_spectral_density(grid, field, omega)
    return params, grid, field, dL_z


def test_parse_formats_and_build_plot_style() -> None:
    assert parse_plot_formats("pdf") == ("pdf",)
    assert parse_plot_formats(" PDF , .PNG ") == ("pdf", "png")
    with pytest.raises(ValueError, match="At least one"):
        parse_plot_formats(" , . ")

    style = build_plot_style(
        titles=False,
        axis_labels=False,
        colorbar=False,
        grid=False,
        legend=False,
        ticks=False,
        formats="png,pdf",
    )
    assert style == PlotStyle(
        show_titles=False,
        show_axis_labels=False,
        show_colorbar=False,
        show_grid=False,
        show_legend=False,
        show_ticks=False,
        formats=("png", "pdf"),
    )


@pytest.mark.parametrize("shape", ["rect", "disk"])
def test_standalone_detector_plots_and_style_toggles(shape: str) -> None:
    params, grid, field, dL_z = _sample_detector_data(shape)
    clean_style = PlotStyle(
        show_titles=False,
        show_axis_labels=False,
        show_colorbar=False,
        show_grid=False,
        show_legend=False,
        show_ticks=False,
    )
    full_style = PlotStyle()

    # 1. plot_detector_field_map: full vs clean
    fig_full = plt.figure()
    plot_detector_field_map(
        fig_full,
        np.real(field[:, :, 0]),
        extent=(-5.0, 5.0, -5.0, 5.0),
        title="$E_x$",
        local_coords_2d=grid.local_coords_2d if shape == "disk" else None,
        scale=4.0,
        disk_radius=params.radius
        if isinstance(params, DiskDetectorParameters)
        else None,
        style=full_style,
    )
    assert fig_full._suptitle is not None and fig_full._suptitle.get_text() != ""  # pyright: ignore[reportAttributeAccessIssue]
    assert len(fig_full.axes) == 2  # main axes + colorbar
    assert fig_full.axes[0].get_title() == "$E_x$"
    assert fig_full.axes[0].get_xlabel() != ""
    assert fig_full.axes[0].get_ylabel() != ""
    assert any(line.get_visible() for line in fig_full.axes[0].get_xgridlines())
    assert len(fig_full.axes[0].get_xticks()) > 0
    plt.close(fig_full)

    fig_clean = plt.figure()
    plot_detector_field_map(
        fig_clean,
        np.real(field[:, :, 0]),
        extent=(-5.0, 5.0, -5.0, 5.0),
        title="$E_x$",
        local_coords_2d=grid.local_coords_2d if shape == "disk" else None,
        scale=4.0,
        disk_radius=params.radius
        if isinstance(params, DiskDetectorParameters)
        else None,
        style=clean_style,
    )
    assert fig_clean._suptitle is None  # pyright: ignore[reportAttributeAccessIssue]
    assert len(fig_clean.axes) == 1  # no colorbar
    assert fig_clean.axes[0].get_title() == ""
    assert fig_clean.axes[0].get_xlabel() == ""
    assert fig_clean.axes[0].get_ylabel() == ""
    assert not any(line.get_visible() for line in fig_clean.axes[0].get_xgridlines())
    assert len(fig_clean.axes[0].get_xticks()) == 0
    assert len(fig_clean.axes[0].get_yticks()) == 0
    plt.close(fig_clean)

    # 2. plot_detector_oam_density
    for st, expected_axes in ((full_style, 2), (clean_style, 1)):
        fig = plt.figure()
        plot_detector_oam_density(
            fig,
            grid.local_coords_2d,
            dL_z,
            laser_wavelength=10.0,
            area_weights=grid.area_weights_2d,
            detector_parameters=params,
            style=st,
        )
        assert len(fig.axes) == expected_axes
        if st.show_titles:
            assert "OAM" in fig.axes[0].get_title()
        else:
            assert fig.axes[0].get_title() == ""
            assert fig.axes[0].get_xlabel() == ""
        plt.close(fig)

    # 3. plot_detector_vortex_phase
    for st, expected_axes in ((full_style, 2), (clean_style, 1)):
        fig = plt.figure()
        plot_detector_vortex_phase(
            fig,
            grid.local_coords_2d,
            field,
            laser_wavelength=10.0,
            wave_number=0.1,
            detector_parameters=params,
            style=st,
        )
        assert len(fig.axes) == expected_axes
        assert (fig.axes[0].get_title() != "") == st.show_titles
        plt.close(fig)

    # 4. plot_detector_transverse_oam_density
    for st, expected_axes in ((full_style, 2), (clean_style, 1)):
        fig = plt.figure()
        plot_detector_transverse_oam_density(
            fig,
            grid.local_coords_2d,
            dL_z,
            theta_tilt=0.25,
            laser_wavelength=10.0,
            detector_parameters=params,
            style=st,
        )
        assert len(fig.axes) == expected_axes
        assert (fig.axes[0].get_title() != "") == st.show_titles
        plt.close(fig)

    # 5. plot_detector_radiation_and_oam
    fig_rad_clean = plt.figure()
    plot_detector_radiation_and_oam(
        fig_rad_clean,
        grid.local_coords_2d,
        field,
        dL_z,
        laser_wavelength=10.0,
        area_weights=grid.area_weights_2d,
        detector_parameters=params,
        style=clean_style,
    )
    assert len(fig_rad_clean.axes) == 3  # no colorbars
    assert fig_rad_clean._suptitle is None  # pyright: ignore[reportAttributeAccessIssue]
    assert all(ax.get_title() == "" for ax in fig_rad_clean.axes)
    plt.close(fig_rad_clean)


def test_noncollinearity_and_other_plots_style_toggles() -> None:
    gamma = 2.0
    theta_in_deg = 30.0
    theta_in = math.radians(theta_in_deg)
    beta = math.sqrt(1.0 - 1.0 / (gamma**2))
    _, theta_re, _, phi = compute_relativistic_reflection_parameters(gamma, theta_in)
    _, _, theta_tilt, _, _ = compute_oam_tilt_angle_chen(gamma, theta_in)

    clean_style = PlotStyle(
        show_titles=False,
        show_axis_labels=False,
        show_colorbar=False,
        show_grid=False,
        show_legend=False,
        show_ticks=False,
    )

    for st in (PlotStyle(), clean_style):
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
        ax_vec = fig_vec.axes[0]
        assert (ax_vec.get_title() != "") == st.show_titles
        assert (ax_vec.get_xlabel() != "") == st.show_axis_labels
        assert (ax_vec.get_legend() is not None) == st.show_legend
        assert (
            any(line.get_visible() for line in ax_vec.get_xgridlines()) == st.show_grid
        )
        assert (len(ax_vec.get_xticks()) > 0) == st.show_ticks
        plt.close(fig_vec)

        fig_curves = plt.figure()
        plot_oam_noncollinearity_tilt_curves(
            fig_curves, beta, gamma, theta_in_deg, phi, theta_tilt, style=st
        )
        ax_curves = fig_curves.axes[0]
        assert (ax_curves.get_title() != "") == st.show_titles
        assert (ax_curves.get_xlabel() != "") == st.show_axis_labels
        assert (ax_curves.get_legend() is not None) == st.show_legend
        assert (
            any(line.get_visible() for line in ax_curves.get_xgridlines())
            == st.show_grid
        )
        assert (len(ax_curves.get_xticks()) > 0) == st.show_ticks
        plt.close(fig_curves)

    # Spectrum, momentum, angular momentum distribution
    freqs = np.linspace(0.04, 0.08, 16)
    spec = np.ones((16, 3), dtype=np.complex128)
    fig_spec = plt.figure()
    plot_scattered_radiation_spectrum(fig_spec, 0.057, freqs, spec, style=clean_style)
    assert all(ax.get_title() == "" and ax.get_xlabel() == "" for ax in fig_spec.axes)
    plt.close(fig_spec)

    pos = np.random.default_rng(0).normal(size=(32, 3))
    vals = np.linspace(-1.0, 1.0, 32)
    for fn in (plot_final_momentum_distribution, plot_angular_momentum_distribution):
        fig_dist = plt.figure()
        fn(fig_dist, pos, 2.0, vals, style=clean_style)
        assert len(fig_dist.axes) == 1
        assert fig_dist.axes[0].get_title() == ""
        assert fig_dist.axes[0].get_xlabel() == ""
        plt.close(fig_dist)


def test_serialization_config_and_run_dir_helpers(tmp_path: Path) -> None:
    rect = DetectorParameters(width=10.0, height=12.0, grid_size_x=8, grid_size_y=6)
    disk = DiskDetectorParameters(
        radius=15.0, num_radial=10, num_azimuthal=12, radial_sampling="equal-area"
    )

    rect_loaded = detector_parameters_from_config(
        {
            "detector_parameters": {
                "width": 10.0,
                "height": 12.0,
                "grid_size_x": 8,
                "grid_size_y": 6,
            }
        }
    )
    assert rect_loaded == rect

    disk_loaded = detector_parameters_from_config(
        {
            "detector_parameters": {
                "radius": 15.0,
                "num_radial": 10,
                "num_azimuthal": 12,
                "radial_sampling": "equal-area",
            }
        }
    )
    assert disk_loaded == disk

    # Legacy fallbacks from local_coords_2d
    rect_grid = build_detector_grid(rect, distance=100.0)
    inferred_rect = detector_parameters_from_config({}, rect_grid.local_coords_2d)
    assert inferred_rect == rect

    disk_grid = build_detector_grid(disk, distance=100.0)
    inferred_disk = detector_parameters_from_config(
        {
            "detector_shape": "disk",
            "detector_width_lambda": 3.0,
            "laser_parameters": {"wavelength": 10.0},
        },
        disk_grid.local_coords_2d,
    )
    assert isinstance(inferred_disk, DiskDetectorParameters)
    assert inferred_disk.radius == pytest.approx(15.0)
    assert inferred_disk.num_radial == 10
    assert inferred_disk.num_azimuthal == 12

    with pytest.raises(ValueError, match="Cannot reconstruct"):
        detector_parameters_from_config({})

    # resolve_existing_run_directory
    with pytest.raises(ValueError, match="--plot-only"):
        resolve_existing_run_directory("flying_mirror", runs_root=tmp_path)

    with pytest.raises(FileNotFoundError, match="configuration.json"):
        resolve_existing_run_directory(
            "flying_mirror", run_dir=tmp_path / "missing", runs_root=tmp_path
        )

    tagged_dir = tmp_path / "flying_mirror" / "custom_tag"
    tagged_dir.mkdir(parents=True)
    save_json(tagged_dir / "configuration.json", {"ok": True})
    assert (
        resolve_existing_run_directory(
            "flying_mirror", run_tag="custom_tag", runs_root=tmp_path
        )
        == tagged_dir
    )

    latest_dir = tmp_path / "flying_mirror" / "theta_0deg_latest"
    latest_dir.mkdir(parents=True)
    save_json(latest_dir / "configuration.json", {"ok": True})
    assert (
        resolve_existing_run_directory(
            "flying_mirror",
            overwrite=True,
            overwrite_run_tag="theta_0deg_latest",
            runs_root=tmp_path,
        )
        == latest_dir
    )


def _create_synthetic_flying_mirror_run(
    run_dir: Path, include_particles: bool = True
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    params, grid, field, dL_z = _sample_detector_data("rect")
    wavelength = 100.0
    waist = 625.0
    cfg = {
        "laser_parameters": {
            "frequency": DEFAULT_LASER_FREQUENCY,
            "wavelength": wavelength,
            "amplitude": 0.5,
            "waist_radius": waist,
            "radial_index": 0,
            "azimuthal_index": 1,
        },
        "gamma": 2.0,
        "beta": math.sqrt(0.75),
        "incidence_angle_deg": 30.0,
        "incidence_angle_rad": math.radians(30.0),
        "theta_re_rad": 0.1,
        "doppler_factor": 10.0,
        "reflected_frequency_au": 10.0 * DEFAULT_LASER_FREQUENCY,
        "reflected_wavelength_um": 0.08,
        "actual_detector_distance_lambda": 2.0,
        "detector_shape": "rect",
        "detector_parameters": params,
    }
    save_json(run_dir / "configuration.json", cfg)
    np.save(run_dir / "detector_local_coords.npy", grid.local_coords_2d)
    np.save(run_dir / "detector_area_weights.npy", grid.area_weights_2d)
    np.save(run_dir / "detector_electric_field.npy", field)
    np.save(run_dir / "detector_dL_z.npy", dL_z)
    np.save(run_dir / "spectrum_frequencies.npy", np.linspace(0.4, 0.7, 16))
    np.save(
        run_dir / "spectrum_electric_field.npy",
        np.ones((16, 3), dtype=np.complex128),
    )
    if include_particles:
        rng = np.random.default_rng(42)
        pos4 = np.column_stack([np.zeros(24), rng.normal(scale=100.0, size=(24, 3))])
        mom4 = np.column_stack(
            [
                np.full(24, 2.0 * SPEED_OF_LIGHT),
                rng.normal(size=(24, 3)),
            ]
        )
        np.save(run_dir / "initial_positions.npy", pos4)
        np.save(run_dir / "initial_momenta.npy", mom4)
        np.save(run_dir / "final_positions.npy", pos4)
        np.save(run_dir / "final_momenta.npy", mom4)


def test_plot_flying_mirror_and_extended_oam_run_reuse(tmp_path: Path) -> None:
    fm_dir = tmp_path / "fm_full"
    _create_synthetic_flying_mirror_run(fm_dir, include_particles=True)
    style = PlotStyle(formats=("png", "pdf"))

    plot_flying_mirror_run(fm_dir, style=style)
    expected_fm = [
        "experimental_setup",
        "final_momenta",
        "final_angular_momenta",
        "electric_field_spectrum",
        "detector_radiation_and_oam",
        "detector_oam_density",
        "detector_vortex_phase",
        "electric_field_x",
        "electric_field_y",
        "electric_field_z",
        "electric_field_norm",
    ]
    for stem in expected_fm:
        assert (fm_dir / f"{stem}.png").exists()
        assert (fm_dir / f"{stem}.pdf").exists()

    # Run extended OAM in same dir: reuses detector_oam_density and writes split plots
    oam_mtime_before = (fm_dir / "detector_oam_density.png").stat().st_mtime_ns
    summary = plot_extended_oam_run(fm_dir, style=style)
    assert summary["incidence_angle_deg"] == pytest.approx(30.0)
    assert (fm_dir / "detector_oam_density.png").stat().st_mtime_ns == oam_mtime_before
    for stem in (
        "extended_oam_vector_configuration",
        "extended_oam_tilt_angles",
        "extended_oam_transverse_oam_density",
    ):
        assert (fm_dir / f"{stem}.png").exists()
        assert (fm_dir / f"{stem}.pdf").exists()
    assert not (fm_dir / "extended_oam_detector_decomposition.png").exists()
    assert not (fm_dir / "extended_oam_noncollinearity_geometry.png").exists()
    assert (fm_dir / "extended_oam_diagnostics_summary.json").exists()

    # Fresh output_dir for extended OAM generates detector_oam_density when absent
    ext_only_dir = tmp_path / "ext_only"
    plot_extended_oam_run(
        fm_dir, output_dir=ext_only_dir, style=PlotStyle(formats=("png",))
    )
    assert (ext_only_dir / "detector_oam_density.png").exists()
    assert (ext_only_dir / "extended_oam_vector_configuration.png").exists()
    assert (ext_only_dir / "extended_oam_tilt_angles.png").exists()
    assert (ext_only_dir / "extended_oam_transverse_oam_density.png").exists()

    # Legacy flying mirror run without particle arrays still succeeds
    legacy_dir = tmp_path / "fm_legacy"
    _create_synthetic_flying_mirror_run(legacy_dir, include_particles=False)
    plot_flying_mirror_run(legacy_dir, style=PlotStyle(formats=("pdf",)))
    assert (legacy_dir / "detector_oam_density.pdf").exists()
    assert (legacy_dir / "electric_field_norm.pdf").exists()
    assert not (legacy_dir / "experimental_setup.pdf").exists()


def test_remaining_run_plotters(tmp_path: Path) -> None:
    style = PlotStyle(formats=("pdf",))

    # 1. oam_transfer
    oam_dir = tmp_path / "oam_transfer"
    _create_synthetic_flying_mirror_run(oam_dir, include_particles=True)
    save_json(
        oam_dir / "configuration.json",
        {
            "a_0": 0.1,
            "electrons_initial_gamma": 2.0,
            "central_frequency_au": 0.5,
            "laser_parameters": {
                "frequency": DEFAULT_LASER_FREQUENCY,
                "wavelength": 100.0,
                "amplitude": 0.5,
                "waist_radius": 625.0,
            },
            "detector_parameters": {
                "width": 40.0,
                "height": 40.0,
                "grid_size_x": 16,
                "grid_size_y": 16,
            },
        },
    )
    plot_oam_transfer_run(oam_dir, style=style)
    assert (oam_dir / "detector_oam_density.pdf").exists()
    assert (oam_dir / "detector_vortex_phase.pdf").exists()

    # 2. doppler_shift
    doppler_dir = tmp_path / "doppler_shift"
    doppler_dir.mkdir()
    save_json(
        doppler_dir / "configuration.json",
        {
            "a_0": 0.1,
            "electrons_initial_gamma": 2.0,
            "central_frequency_au": 0.5,
            "laser_parameters": {"frequency": DEFAULT_LASER_FREQUENCY},
        },
    )
    np.save(doppler_dir / "spectrum_frequencies.npy", np.linspace(0.3, 0.7, 16))
    np.save(
        doppler_dir / "spectrum_electric_field.npy",
        np.ones((16, 3), dtype=np.complex128),
    )
    plot_doppler_shift_run(doppler_dir, style=style)
    assert (doppler_dir / "electric_field_spectrum.pdf").exists()

    # 3. single_electron
    single_dir = tmp_path / "single_electron"
    single_dir.mkdir()
    save_json(
        single_dir / "configuration.json",
        {
            "laser_parameters": {"frequency": DEFAULT_LASER_FREQUENCY},
            "pulse_parameters": {
                "phi_0": 100.0,
                "tau_0": 20.0,
                "peak_duration_periods": 4,
            },
        },
    )
    t = np.linspace(0.0, 10.0, 20)
    np.savez(
        single_dir / "trajectory.npz",
        timestamps=t,
        positions=np.column_stack([t, np.sin(t), np.cos(t), 0.1 * t]),
        momenta=np.column_stack(
            [np.full_like(t, SPEED_OF_LIGHT), 0.1 * np.cos(t), 0.1 * np.sin(t), t]
        ),
        oscillatory_kernel_exponents=0.5 * t,
        electric_field_multipliers=np.ones((20, 3), dtype=np.complex128),
        magnetic_field_multipliers=np.ones((20, 3), dtype=np.complex128),
    )
    plot_single_electron_run(single_dir, style=style)
    for stem in (
        "laser_pulse_envelope",
        "trajectory_positions",
        "trajectory_momenta",
        "oscillatory_kernel_exponents",
        "oscillatory_kernel",
        "electric_field_multipliers",
        "magnetic_field_multipliers",
    ):
        assert (single_dir / f"{stem}.pdf").exists()

    # 4. nanofiber & 5. two_stage
    params, grid, field, dL_z = _sample_detector_data("disk")
    for kind, prefix, extra_cfg in (
        (
            "nanofiber",
            "",
            {"radiation_frequency": DEFAULT_LASER_FREQUENCY},
        ),
        (
            "two_stage",
            "high_freq_",
            {"omega_high_au": 50.0, "photon_energy_high_kev": 1.36},
        ),
    ):
        run_d = tmp_path / kind
        run_d.mkdir()
        save_json(
            run_d / "configuration.json",
            {
                "laser_parameters": {
                    "frequency": DEFAULT_LASER_FREQUENCY,
                    "wavelength": 100.0,
                    "waist_radius": 300.0,
                    "azimuthal_index": 1,
                },
                "laser_period": 110.0,
                "fiber_radius_lambda": 0.5,
                "fiber_length_lambda": 15.0,
                "t_final_periods": 20.0,
                "j_z": 2,
                "detector_parameters": params,
                **extra_cfg,
            },
        )
        pos4 = np.column_stack(
            [np.zeros(24), np.random.default_rng(1).uniform(-20, 20, size=(24, 3))]
        )
        mom4 = np.column_stack([np.full(24, 1.5 * SPEED_OF_LIGHT), np.ones((24, 3))])
        np.save(run_d / "final_positions.npy", pos4)
        np.save(run_d / "final_momenta.npy", mom4)
        np.save(run_d / "lz_history.npy", np.linspace(0.0, 1.0, 10))
        np.savez(
            run_d / "snapshots.npz",
            times=np.array([10.0]),
            positions=pos4[None, ...],
            momenta=mom4[None, ...],
        )
        np.save(run_d / "detector_positions.npy", grid.local_coords_2d)
        np.save(run_d / "detector_area_weights.npy", grid.area_weights_2d)
        np.save(run_d / "detector_electric_field.npy", field)
        np.save(run_d / "detector_dL_z.npy", dL_z)
        np.save(run_d / "spectrum_frequencies.npy", np.linspace(0.03, 0.08, 16))
        np.save(
            run_d / "spectrum_electric_field.npy",
            np.ones((16, 3), dtype=np.complex128),
        )
        if kind == "nanofiber":
            plot_nanofiber_run(run_d, style=style)
        else:
            plot_two_stage_run(run_d, style=style)
        assert (run_d / f"{prefix}detector_oam_density.pdf").exists()
        assert (run_d / f"{prefix}detector_vortex_phase.pdf").exists()
        assert (run_d / "microbunching_spatial_10.0T0.pdf").exists()
        assert (run_d / "bam_evolution.pdf").exists()


def test_cli_plot_only_smoke(tmp_path: Path) -> None:
    fm_dir = tmp_path / "fm_cli"
    _create_synthetic_flying_mirror_run(fm_dir, include_particles=True)
    out_dir = tmp_path / "cli_out"

    fm_mod = _load_script_module("flying_mirror_reflection.py")
    ext_mod = _load_script_module("extended_oam_diagnostics.py")

    runner = CliRunner()

    fm_app = typer.Typer()
    fm_app.command()(fm_mod.main)
    res1 = runner.invoke(
        fm_app,
        [
            "--plot-only",
            "--run-dir",
            str(fm_dir),
            "--plot-output-dir",
            str(out_dir),
            "--no-plot-titles",
            "--no-plot-axis-labels",
            "--no-plot-colorbar",
            "--no-plot-grid",
            "--plot-formats",
            "png",
        ],
    )
    assert res1.exit_code == 0, res1.output
    assert (out_dir / "detector_oam_density.png").exists()
    assert (out_dir / "electric_field_norm.png").exists()

    ext_app = typer.Typer()
    ext_app.command()(ext_mod.generate_extended_diagnostics)
    res2 = runner.invoke(
        ext_app,
        [
            str(fm_dir),
            str(out_dir),
            "--no-plot-titles",
            "--no-plot-axis-labels",
            "--plot-formats",
            "png",
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert (out_dir / "extended_oam_vector_configuration.png").exists()
    assert (out_dir / "extended_oam_tilt_angles.png").exists()
    assert (out_dir / "extended_oam_transverse_oam_density.png").exists()
