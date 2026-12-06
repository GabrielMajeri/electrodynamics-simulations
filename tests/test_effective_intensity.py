import importlib.util
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from typer.testing import CliRunner

from electrodynamics.beams import GaussianBeamParameters, LaguerreGaussBeamParameters
from electrodynamics.constants import (
    DEFAULT_LASER_FREQUENCY,
    ELECTRON_CHARGE,
    ELECTRON_MASS,
    SPEED_OF_LIGHT,
)
from electrodynamics.energy import compute_beam_transverse_intensity_normalized
from electrodynamics.plotting import (
    EffectiveIntensityPlotData,
    build_plot_style,
    plot_effective_intensity_overview,
    plot_electron_intensity_distribution,
    plot_incoming_laser_profile,
)
from electrodynamics.polarization import Polarizations
from electrodynamics.scaling import (
    analyze_disk_effective_intensity,
    compute_lg_ring_peaks_and_nulls,
    format_disk_intensity_report,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_effective_intensity_module():
    path = REPO_ROOT / "scripts" / "effective_laser_intensity.py"
    spec = importlib.util.spec_from_file_location("effective_laser_intensity", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_lg_beam(
    *, p: int = 2, l: int = -2, a_0: float = 0.1, waist_lambda: float = 20.0
) -> LaguerreGaussBeamParameters:
    omega = DEFAULT_LASER_FREQUENCY
    wavelength = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    amplitude = a_0 * ELECTRON_MASS * SPEED_OF_LIGHT * omega / abs(ELECTRON_CHARGE)
    return LaguerreGaussBeamParameters(
        frequency=omega,
        wavelength=wavelength,
        amplitude=amplitude,
        polarization=Polarizations.RIGHT_CIRCULAR.value,
        waist_radius=waist_lambda * wavelength,
        radial_index=p,
        azimuthal_index=l,
    )


def test_compute_lg_ring_peaks_and_nulls_analytical() -> None:
    w = 10.0

    # Gaussian and LG(0, 0)
    peaks_g, nulls_g = compute_lg_ring_peaks_and_nulls(w, is_lg=False)
    np.testing.assert_allclose(peaks_g, [0.0])
    assert len(nulls_g) == 0

    peaks_00, nulls_00 = compute_lg_ring_peaks_and_nulls(w, p=0, l=0, is_lg=True)
    np.testing.assert_allclose(peaks_00, [0.0])
    assert len(nulls_00) == 0

    # LG(0, -3): single ring peak at w * sqrt(3 / 2), vortex null at 0
    peaks_03, nulls_03 = compute_lg_ring_peaks_and_nulls(w, p=0, l=-3, is_lg=True)
    np.testing.assert_allclose(peaks_03, [w * math.sqrt(1.5)], rtol=1e-12)
    np.testing.assert_allclose(nulls_03, [0.0])

    # LG(2, -2): L_2^2(xi) = 0.5 * (xi - 2) * (xi - 6) -> r_null / w in {0, 1, sqrt(3)}
    peaks_22, nulls_22 = compute_lg_ring_peaks_and_nulls(w, p=2, l=-2, is_lg=True)
    np.testing.assert_allclose(
        nulls_22, [0.0, w * 1.0, w * math.sqrt(3.0)], rtol=1e-12, atol=1e-12
    )
    assert len(peaks_22) == 3

    beam = _make_lg_beam(p=2, l=-2)
    peaks_beam, nulls_beam = compute_lg_ring_peaks_and_nulls(
        beam.waist_radius, p=2, l=-2
    )
    null_vals = compute_beam_transverse_intensity_normalized(
        beam, nulls_beam, np.zeros_like(nulls_beam), 0.0
    )
    np.testing.assert_allclose(null_vals, 0.0, atol=1e-14)

    # Verify each peak is strictly a local maximum
    eps = 1e-4 * beam.waist_radius
    for r_pk in peaks_beam:
        vals = compute_beam_transverse_intensity_normalized(
            beam,
            np.array([r_pk - eps, r_pk, r_pk + eps]),
            np.zeros(3),
            0.0,
        )
        assert vals[1] > vals[0]
        assert vals[1] > vals[2]


def test_analyze_disk_effective_intensity_invariants() -> None:
    beam = _make_lg_beam(p=2, l=-2, a_0=0.2, waist_lambda=25.0)
    disk_radius = 2.5 * beam.waist_radius
    analysis = analyze_disk_effective_intensity(
        beam,
        disk_radius=disk_radius,
        a_0=0.2,
        num_electrons=40_000,
        sampling_method="random",
        seed=123,
        grid_size=64,
    )

    # Analytical identity: <I / I_0>_disk = interception_fraction * (w_0 / R_disk)^2
    expected_mean_i0 = analysis.interception_fraction * (
        beam.waist_radius / disk_radius
    ) ** 2
    actual_exact_mean_i0 = analysis.exact_mean_rel * analysis.peak_intensity_norm_i0
    assert actual_exact_mean_i0 == pytest.approx(expected_mean_i0, rel=5e-4)

    # Monte Carlo mean and valley occupancy should closely match exact continuum
    assert analysis.mean_rel == pytest.approx(analysis.exact_mean_rel, abs=0.008)
    assert analysis.frac_below_010 == pytest.approx(
        analysis.exact_frac_below_010, abs=0.01
    )

    # Per-ring breakdown conservation checks
    assert len(analysis.ring_breakdown) == 3
    assert sum(r.electron_fraction for r in analysis.ring_breakdown) == pytest.approx(
        1.0, abs=1e-12
    )
    assert sum(r.exact_area_fraction for r in analysis.ring_breakdown) == pytest.approx(
        1.0, abs=1e-12
    )
    assert sum(r.beam_power_fraction for r in analysis.ring_breakdown) == pytest.approx(
        analysis.interception_fraction, rel=1e-6
    )

    # a_rms consistency: <a_rms^2> = 0.5 * a_0^2 * <I / I_0>
    expected_rms_a = 0.2 * math.sqrt(
        0.5 * float(np.mean(analysis.electron_intensity_norm_i0))
    )
    assert analysis.rms_a_eff == pytest.approx(expected_rms_a, rel=1e-12)

    report = format_disk_intensity_report(analysis)
    assert "LG(p=2, l=-2)" in report
    assert "Deep nulls" in report


def test_analyze_disk_out_of_focus_and_gaussian() -> None:
    omega = DEFAULT_LASER_FREQUENCY
    wavelength = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    w_0 = 20.0 * wavelength
    z_R = (math.pi * w_0**2) / wavelength
    amp = 0.1 * ELECTRON_MASS * SPEED_OF_LIGHT * omega / abs(ELECTRON_CHARGE)

    gauss = GaussianBeamParameters(
        frequency=omega,
        wavelength=wavelength,
        amplitude=amp,
        polarization=Polarizations.LINEAR_X.value,
        waist_radius=w_0,
    )
    analysis = analyze_disk_effective_intensity(
        gauss,
        disk_radius=2.0 * w_0,
        a_0=0.1,
        num_electrons=4096,
        z_position=z_R,
        sampling_method="fibonacci",
        grid_size=48,
    )
    assert analysis.beam_radius_at_z == pytest.approx(math.sqrt(2.0) * w_0, rel=1e-12)
    assert analysis.peak_intensity_norm_i0 == pytest.approx(0.5, rel=1e-12)
    assert analysis.focus_peak_intensity_norm_i0 == pytest.approx(1.0, rel=1e-12)
    assert analysis.exact_frac_below_001 >= 0.0


def test_effective_intensity_plots_and_cli_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beam = _make_lg_beam(p=1, l=1, a_0=0.1, waist_lambda=15.0)
    analysis = analyze_disk_effective_intensity(
        beam,
        disk_radius=2.2 * beam.waist_radius,
        a_0=0.1,
        num_electrons=1024,
        sampling_method="polar-grid",
        grid_size=32,
        num_continuum_nodes=2000,
    )
    plot_data = EffectiveIntensityPlotData(
        mode_label="LG(p=1, l=1)",
        waist_radius=analysis.waist_radius,
        beam_radius_at_z=analysis.beam_radius_at_z,
        disk_radius=analysis.disk_radius,
        z_over_zr=0.0,
        a_0=analysis.a_0,
        peak_a_rms=analysis.peak_a_rms,
        peak_intensity_w_cm2=analysis.peak_intensity_w_cm2,
        num_electrons=analysis.num_electrons,
        sampling_method=analysis.sampling_method,
        grid_x=analysis.grid_x,
        grid_y=analysis.grid_y,
        grid_intensity_rel=analysis.grid_intensity_rel,
        radial_r=analysis.radial_profile_r,
        radial_intensity_rel=analysis.radial_profile_intensity_rel,
        radial_a_rms=analysis.radial_profile_a_rms,
        ring_peak_radii=analysis.ring_peak_radii,
        ring_peak_intensities_rel=analysis.ring_peak_intensities_rel,
        null_radii=analysis.null_radii,
        electron_positions_3d=analysis.electron_positions_3d,
        electron_intensity_rel=analysis.electron_intensity_rel,
        electron_a_rms=analysis.electron_a_rms,
        continuum_quad_intensity_rel=analysis.continuum_quad_intensity_rel,
        continuum_quad_a_rms=analysis.continuum_quad_a_rms,
        continuum_cdf_intensity_rel=analysis.continuum_cdf_intensity_rel,
        continuum_cdf_prob=analysis.continuum_cdf_prob,
        mean_rel=analysis.mean_rel,
        median_rel=analysis.percentiles_rel["p50"],
        rms_a_eff=analysis.rms_a_eff,
        frac_below_010=analysis.frac_below_010,
        frac_above_050=analysis.frac_above_050,
    )

    style = build_plot_style(titles=False, legend=False, formats="png")
    for fn, figsize in (
        (plot_effective_intensity_overview, (8.0, 7.0)),
        (plot_incoming_laser_profile, (8.0, 3.5)),
        (plot_electron_intensity_distribution, (10.0, 3.5)),
    ):
        fig = plt.figure(figsize=figsize)
        fn(fig, plot_data, style=style)
        plt.close(fig)

    # CLI end-to-end + --plot-only roundtrip in isolated tmp_path
    monkeypatch.chdir(tmp_path)
    mod = _load_effective_intensity_module()
    import typer

    app = typer.Typer()
    app.command()(mod.main)
    runner = CliRunner()

    res = runner.invoke(
        app,
        [
            "--radial-index",
            "2",
            "--azimuthal-index",
            "-2",
            "--num-electrons",
            "2048",
            "--grid-size",
            "32",
            "--run-tag",
            "test_run",
            "--plot-formats",
            "png",
        ],
    )
    assert res.exit_code == 0, res.output

    run_dir = tmp_path / "runs" / "effective_laser_intensity" / "test_run"
    assert (run_dir / "configuration.json").is_file()
    assert (run_dir / "effective_intensity_summary.json").is_file()
    assert (run_dir / "effective_intensity_data.npz").is_file()
    for stem in (
        "effective_laser_intensity_overview",
        "laser_beam_profile",
        "electron_intensity_distribution",
    ):
        assert (run_dir / f"{stem}.png").is_file()

    # --plot-only regeneration to a separate directory
    replot_dir = tmp_path / "replot"
    res2 = runner.invoke(
        app,
        [
            "--plot-only",
            "--run-dir",
            str(run_dir),
            "--plot-output-dir",
            str(replot_dir),
            "--no-plot-titles",
            "--plot-formats",
            "pdf",
        ],
    )
    assert res2.exit_code == 0, res2.output
    for stem in (
        "effective_laser_intensity_overview",
        "laser_beam_profile",
        "electron_intensity_distribution",
    ):
        assert (replot_dir / f"{stem}.pdf").is_file()
