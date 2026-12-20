"""Unit, physics, plotting, and CLI tests for Phase 4 LG mode decomposition."""

import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from typer.testing import CliRunner

from electrodynamics.analysis.lg_modes import (
    LGBeamParameters,
    analyze_run_lg_modes,
    backpropagate_source_waist,
    compare_runs_multiplane_lg_modes,
    compute_azimuthal_oam_spectrum,
    compute_basis_gram_matrix,
    decompose_lg_modes,
    eval_lg_mode_2d,
    fit_lg_basis_parameters,
    verify_lg_hypothesis,
    verify_multiplane_gouy_invariance,
)
from electrodynamics.analysis.scaling import compute_paraxial_scaling
from electrodynamics.cli import app as edsim_app
from electrodynamics.constants import DEFAULT_LASER_FREQUENCY, SPEED_OF_LIGHT
from electrodynamics.detectors import DiskDetector, FixedPlacement, RectDetector
from electrodynamics.dynamics import LabTimeRK4
from electrodynamics.engine import (
    Detector2D,
    LaserUnits,
    RunConfig,
    SimulationConfig,
    TimeGrid,
)
from electrodynamics.engine.config import compute_simulation_kinematics
from electrodynamics.io import RunStore
from electrodynamics.io.serialization import to_json_compatible
from electrodynamics.optics import ConstantEnvelope, LaserPulse, Polarizations
from electrodynamics.plotting import (
    PlotStyle,
    plot_lg_field_reconstruction,
    plot_lg_modal_spectrum,
    plot_lg_multiplane_invariance,
)
from electrodynamics.targets import (
    AtRest,
    MonoenergeticBeam,
    SingleElectronGeometry,
    Target,
)
from tests.helpers import make_lg_beam


def _make_paraxial_lg_field(
    grid,
    omega: float,
    modes: list[tuple[int, int, complex, complex]],
    *,
    w0: float,
    z_prop: float,
    center_x: float = 0.0,
    center_y: float = 0.0,
    phase_reference: str = "spherical-subtracted",
    include_gouy: bool = True,
) -> tuple[np.ndarray, float, float, float]:
    """Synthesizes an exact paraxial LG superposition at distance ``z_prop`` from waist."""
    k_1 = omega / SPEED_OF_LIGHT
    lambda_1 = (2.0 * math.pi) / k_1
    z_r = (math.pi * w0**2) / lambda_1
    w_z = w0 * math.sqrt(1.0 + (z_prop / z_r) ** 2)
    curv_inv = z_prop / (z_prop**2 + z_r**2)
    psi_g = math.atan2(z_prop, z_r)

    x = grid.local_coords_2d[..., 0]
    y = grid.local_coords_2d[..., 1]
    dist = float(np.mean(np.abs(grid.local_coords_2d[..., 2])))
    if phase_reference == "spherical-subtracted":
        mode_curv = curv_inv - (1.0 / dist)
    else:
        mode_curv = curv_inv

    e_perp = np.zeros((*grid.grid_shape, 2), dtype=np.complex128)
    for p, l, cx_amp, cy_amp in modes:
        gouy = (
            np.exp(-1j * (2 * p + abs(l) + 1) * psi_g) if include_gouy else 1.0 + 0.0j
        )
        psi = eval_lg_mode_2d(
            x,
            y,
            w_z,
            p,
            l,
            wave_number=k_1,
            curvature_inv=mode_curv,
            center_x=center_x,
            center_y=center_y,
        )
        e_perp[..., 0] += cx_amp * gouy * psi
        e_perp[..., 1] += cy_amp * gouy * psi

    if phase_reference == "spherical-subtracted":
        r_sq = np.square(x) + np.square(y)
        delta_r = r_sq / (np.sqrt(dist**2 + r_sq) + dist)
        e_perp = e_perp * np.exp(1j * k_1 * delta_r)[..., None]

    field = np.zeros((*grid.grid_shape, 3), dtype=np.complex128)
    field[..., :2] = e_perp
    return field, w_z, curv_inv, psi_g


def test_gram_matrix_orthonormality() -> None:
    waist = 5.0
    disk = DiskDetector(
        radius=6.0 * waist,
        num_radial=48,
        num_azimuthal=64,
        radial_sampling="gauss-legendre",
    ).build_grid(distance=200.0, direction=-1)
    gram_disk, err_disk, cond_disk = compute_basis_gram_matrix(
        disk, waist=waist, p_max=5, l_max=4
    )
    assert gram_disk.shape == (6 * 9, 6 * 9)
    assert err_disk < 1e-10
    assert cond_disk == pytest.approx(1.0, abs=1e-9)

    rect = RectDetector(
        width=11.0 * waist,
        height=11.0 * waist,
        grid_size_x=96,
        grid_size_y=96,
    ).build_grid(distance=200.0, direction=-1)
    _, err_rect, cond_rect = compute_basis_gram_matrix(
        rect, waist=waist, p_max=4, l_max=4
    )
    assert err_rect < 1e-5
    assert cond_rect == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("detector_kind", ["disk", "rect"])
@pytest.mark.parametrize("phase_ref", ["spherical-subtracted", "planar"])
def test_complex_single_and_multimode_recovery(
    detector_kind: str, phase_ref: str
) -> None:
    omega = 2.0
    lambda_1 = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    w0 = 4.0 * lambda_1
    z_r = (math.pi * w0**2) / lambda_1
    dist = 2.5 * z_r
    w_det = w0 * math.sqrt(1.0 + (dist / z_r) ** 2)

    if detector_kind == "disk":
        geom = DiskDetector(
            radius=4.5 * w_det,
            num_radial=48,
            num_azimuthal=64,
            radial_sampling="gauss-legendre",
        )
    else:
        geom = RectDetector(
            width=9.0 * w_det,
            height=9.0 * w_det,
            grid_size_x=96,
            grid_size_y=96,
        )
    grid = geom.build_grid(distance=dist, direction=-1)

    # Single mode LG_{1, -2}
    single_modes = [(1, -2, 1.2 + 0.4j, -0.3 + 0.5j)]
    field_single, _, curv_true, _ = _make_paraxial_lg_field(
        grid,
        omega,
        single_modes,
        w0=w0,
        z_prop=dist,
        phase_reference=phase_ref,
        include_gouy=False,
    )
    params_single = fit_lg_basis_parameters(
        grid,
        field_single,
        omega,
        p_max=5,
        l_max=4,
        target_p=1,
        target_l=-2,
        method="optimize",
        phase_reference=phase_ref,  # type: ignore[arg-type]
    )
    decomp_single = decompose_lg_modes(
        grid,
        field_single,
        omega,
        beam_params=params_single,
        p_max=5,
        l_max=4,
    )
    assert decomp_single.complex_l2_residual < 1e-6
    assert decomp_single.dominant_mode == (1, -2)
    assert decomp_single.dominant_mode_power > 0.999999
    assert params_single.waist == pytest.approx(w_det, rel=1e-4)
    assert params_single.curvature_inv == pytest.approx(curv_true, rel=1e-4)

    # Distinct-l coherent superposition (unique M^2 minimum at true waist & curvature)
    multi_modes = [
        (0, 1, 1.0 + 0.0j, 0.0j),
        (1, -2, 0.5 * np.exp(0.7j), 0.25 * np.exp(-0.4j)),
        (2, 0, 0.4 * np.exp(-1.2j), 0.3 * np.exp(0.9j)),
    ]
    field_multi, _, _, _ = _make_paraxial_lg_field(
        grid,
        omega,
        multi_modes,
        w0=w0,
        z_prop=dist,
        phase_reference=phase_ref,
        include_gouy=False,
    )
    decomp_multi = decompose_lg_modes(
        grid,
        field_multi,
        omega,
        p_max=5,
        l_max=4,
        fit_method="optimize",
        phase_reference=phase_ref,  # type: ignore[arg-type]
    )
    assert decomp_multi.complex_l2_residual < 1e-6

    p_list = decomp_multi.p_values.tolist()
    l_list = decomp_multi.l_values.tolist()
    total_in_pwr = sum(abs(cx) ** 2 + abs(cy) ** 2 for _, _, cx, cy in multi_modes)
    for p, l, cx, cy in multi_modes:
        pi_idx = p_list.index(p)
        li_idx = l_list.index(l)
        expected_p = (abs(cx) ** 2 + abs(cy) ** 2) / total_in_pwr
        assert decomp_multi.power_fraction_total[pi_idx, li_idx] == pytest.approx(
            expected_p, abs=1e-5
        )
    # Relative complex phase between (0, 1) and (1, -2) in x-channel
    c_01 = decomp_multi.coeffs_x[p_list.index(0), l_list.index(1)]
    c_1m2 = decomp_multi.coeffs_x[p_list.index(1), l_list.index(-2)]
    rel_phase = np.angle(c_1m2 * np.conjugate(c_01))
    assert math.cos(rel_phase - 0.7) == pytest.approx(1.0, abs=1e-5)

    # Same-l coherent radial breather (0,1) + (1,1) evaluated at generating basis
    breather_modes = [
        (0, 1, 1.0 + 0.0j, 0.0j),
        (1, 1, 0.5 * np.exp(0.7j), 0.25 * np.exp(-0.4j)),
    ]
    field_breather, _, curv_breather, _ = _make_paraxial_lg_field(
        grid,
        omega,
        breather_modes,
        w0=w0,
        z_prop=dist,
        phase_reference=phase_ref,
        include_gouy=False,
    )

    exact_breather_params = LGBeamParameters(
        waist=w_det,
        curvature_inv=curv_breather,
        residual_curvature_inv=curv_breather - 1.0 / dist,
        curvature_radius=1.0 / curv_breather,
        center_x=0.0,
        center_y=0.0,
        source_waist=w0,
        source_rayleigh_range=z_r,
        waist_axial_offset=0.0,
        gouy_phase_rad=math.atan2(dist, z_r),
        method="exact",
        phase_reference=phase_ref,  # type: ignore[arg-type]
    )
    decomp_breather = decompose_lg_modes(
        grid,
        field_breather,
        omega,
        beam_params=exact_breather_params,
        p_max=5,
        l_max=4,
    )
    assert decomp_breather.complex_l2_residual < 1e-6
    c_b01 = decomp_breather.coeffs_x[p_list.index(0), l_list.index(1)]
    c_b11 = decomp_breather.coeffs_x[p_list.index(1), l_list.index(1)]
    assert math.cos(np.angle(c_b11 * np.conjugate(c_b01)) - 0.7) == pytest.approx(
        1.0, abs=1e-5
    )


def test_circular_polarization_channels_and_spin_orbit_sideband() -> None:
    omega = 1.5
    lambda_1 = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    w0 = 5.0 * lambda_1
    z_r = (math.pi * w0**2) / lambda_1
    dist = 4.0 * z_r
    w_det = w0 * math.sqrt(1.0 + (dist / z_r) ** 2)

    grid = DiskDetector(
        radius=4.5 * w_det,
        num_radial=48,
        num_azimuthal=64,
        radial_sampling="gauss-legendre",
    ).build_grid(distance=dist, direction=-1)

    # E_+ mode at (p=0, l=1) and weak spin-flipped E_- sideband at (p=0, l=3)
    # Note: e_+ = (1, +i)/sqrt(2) -> E_x = 1/sqrt(2), E_y = +i/sqrt(2) gives E_+ = 1, E_- = 0.
    #       e_- = (1, -i)/sqrt(2) -> E_x = 1/sqrt(2), E_y = -i/sqrt(2) gives E_- = 1, E_+ = 0.
    a_plus = 0.9
    a_minus = 0.3 * np.exp(0.5j)
    modes = [
        (0, 1, a_plus / math.sqrt(2.0), 1j * a_plus / math.sqrt(2.0)),
        (0, 3, a_minus / math.sqrt(2.0), -1j * a_minus / math.sqrt(2.0)),
    ]
    field, _, _, _ = _make_paraxial_lg_field(
        grid, omega, modes, w0=w0, z_prop=dist, include_gouy=False
    )
    decomp = decompose_lg_modes(
        grid, field, omega, p_max=4, l_max=5, fit_method="optimize"
    )
    assert decomp.complex_l2_residual < 1e-6

    p0 = decomp.p_values.tolist().index(0)
    l1 = decomp.l_values.tolist().index(1)
    l3 = decomp.l_values.tolist().index(3)

    expected_plus = abs(a_plus) ** 2 / (abs(a_plus) ** 2 + abs(a_minus) ** 2)
    expected_minus = abs(a_minus) ** 2 / (abs(a_plus) ** 2 + abs(a_minus) ** 2)
    assert decomp.power_plus_fraction == pytest.approx(expected_plus, abs=1e-6)
    assert decomp.power_minus_fraction == pytest.approx(expected_minus, abs=1e-6)
    assert decomp.power_fraction_plus[p0, l1] == pytest.approx(expected_plus, abs=1e-6)
    assert decomp.power_fraction_minus[p0, l1] < 1e-10
    assert decomp.power_fraction_minus[p0, l3] == pytest.approx(
        expected_minus, abs=1e-6
    )
    assert decomp.power_fraction_plus[p0, l3] < 1e-10
    assert (decomp.power_plus_fraction + decomp.power_minus_fraction) == pytest.approx(
        1.0, abs=1e-10
    )


@pytest.mark.parametrize("detector_kind", ["disk", "rect"])
def test_parameter_fitting_and_source_backpropagation(detector_kind: str) -> None:
    omega = 1.0
    lambda_1 = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    w0 = 6.0 * lambda_1
    z_r = (math.pi * w0**2) / lambda_1
    z_waist_true = 0.4 * z_r
    det_dist = 2.0 * z_r
    z_prop = det_dist - z_waist_true
    w_det_true = w0 * math.sqrt(1.0 + (z_prop / z_r) ** 2)

    cx_true = 0.25 * w_det_true if detector_kind == "rect" else 0.0
    cy_true = -0.15 * w_det_true if detector_kind == "rect" else 0.0

    if detector_kind == "disk":
        geom = DiskDetector(
            radius=4.5 * w_det_true,
            num_radial=48,
            num_azimuthal=64,
            radial_sampling="gauss-legendre",
        )
    else:
        geom = RectDetector(
            width=10.0 * w_det_true,
            height=10.0 * w_det_true,
            grid_size_x=96,
            grid_size_y=96,
        )
    grid = geom.build_grid(distance=det_dist, direction=-1)
    field, _, curv_true, _ = _make_paraxial_lg_field(
        grid,
        omega,
        [(1, 2, 1.0 + 0.0j, 0.0j)],
        w0=w0,
        z_prop=z_prop,
        center_x=cx_true,
        center_y=cy_true,
        phase_reference="spherical-subtracted",
        include_gouy=False,
    )
    # Apply exact detector-distance spherical carrier around (0, 0) while keeping
    # curvature relative to z_prop in the beam field:
    # _make_paraxial_lg_field used mode_curv = curv_true - 1/det_dist + spherical(det_dist).
    fit_center = detector_kind == "rect"
    params_mom = fit_lg_basis_parameters(
        grid,
        field,
        omega,
        p_max=5,
        l_max=4,
        target_p=1,
        target_l=2,
        method="moments",
        fit_center=fit_center,
        phase_reference="spherical-subtracted",
    )
    assert params_mom.waist == pytest.approx(w_det_true, rel=1e-3)
    assert params_mom.curvature_inv == pytest.approx(curv_true, rel=1e-2)
    assert params_mom.source_waist == pytest.approx(w0, rel=1e-2)

    params_opt = fit_lg_basis_parameters(
        grid,
        field,
        omega,
        p_max=5,
        l_max=4,
        target_p=1,
        target_l=2,
        method="optimize",
        fit_center=fit_center,
        phase_reference="spherical-subtracted",
    )
    assert params_opt.waist == pytest.approx(w_det_true, rel=1e-3)
    assert params_opt.curvature_inv == pytest.approx(curv_true, rel=1e-3)
    assert params_opt.source_waist == pytest.approx(w0, rel=1e-3)
    assert params_opt.waist_axial_offset == pytest.approx(z_waist_true, abs=1e-2 * z_r)
    if fit_center:
        assert params_opt.center_x == pytest.approx(cx_true, abs=1e-3 * w_det_true)
        assert params_opt.center_y == pytest.approx(cy_true, abs=1e-3 * w_det_true)

    # Also test standalone backpropagate_source_waist directly
    src_w, src_zr, offset, gouy = backpropagate_source_waist(
        w_det_true, curv_true, det_dist, lambda_1
    )
    assert src_w == pytest.approx(w0, rel=1e-12)
    assert src_zr == pytest.approx(z_r, rel=1e-12)
    assert offset == pytest.approx(z_waist_true, abs=1e-10)
    assert gouy == pytest.approx(math.atan2(z_prop, z_r), abs=1e-12)


def test_clipped_aperture_least_squares_recovery() -> None:
    omega = 1.5
    lambda_1 = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    w0 = 5.0 * lambda_1
    z_r = (math.pi * w0**2) / lambda_1
    dist = 3.0 * z_r
    w_det = w0 * math.sqrt(1.0 + (dist / z_r) ** 2)

    # Clip radial aperture at 1.25 * w_det so ~30% of power for p=1, l=1 lies outside.
    clipped_disk = DiskDetector(
        radius=1.25 * w_det,
        num_radial=40,
        num_azimuthal=48,
        radial_sampling="gauss-legendre",
    ).build_grid(distance=dist, direction=-1)

    modes = [(0, 1, 0.8 + 0.0j, 0.0j), (1, 1, 0.6 * np.exp(0.4j), 0.0j)]
    field, _, curv_true, _ = _make_paraxial_lg_field(
        clipped_disk, omega, modes, w0=w0, z_prop=dist, include_gouy=False
    )

    known_params = fit_lg_basis_parameters(
        clipped_disk,
        field,
        omega,
        method="moments",
    )
    # Construct exact basis params at true (w_det, curv_true) to isolate clipping bias
    src_w, src_zr, offset, gouy = backpropagate_source_waist(
        w_det, curv_true, dist, lambda_1
    )

    exact_params = LGBeamParameters(
        waist=w_det,
        curvature_inv=curv_true,
        residual_curvature_inv=curv_true - 1.0 / dist,
        curvature_radius=1.0 / curv_true,
        center_x=0.0,
        center_y=0.0,
        source_waist=src_w,
        source_rayleigh_range=src_zr,
        waist_axial_offset=offset,
        gouy_phase_rad=gouy,
        method="exact",
        phase_reference="spherical-subtracted",
    )
    _ = known_params

    decomp_proj = decompose_lg_modes(
        clipped_disk,
        field,
        omega,
        beam_params=exact_params,
        p_max=2,
        l_max=2,
        projection_method="projection",
    )
    decomp_ls = decompose_lg_modes(
        clipped_disk,
        field,
        omega,
        beam_params=exact_params,
        p_max=2,
        l_max=2,
        projection_method="least-squares",
    )

    p_list = decomp_ls.p_values.tolist()
    l_list = decomp_ls.l_values.tolist()
    i0, i1, j1 = p_list.index(0), p_list.index(1), l_list.index(1)

    # Naive projection is biased by clipping & mode non-orthogonality on truncated disk
    assert abs(decomp_proj.power_fraction_total[i0, j1] - 0.64) > 0.05
    # SVD least-squares recovers unbiased true full-plane modal weights & complex field
    assert decomp_ls.power_fraction_total[i0, j1] == pytest.approx(0.64, abs=1e-5)
    assert decomp_ls.power_fraction_total[i1, j1] == pytest.approx(0.36, abs=1e-5)
    assert decomp_ls.complex_l2_residual < 1e-5


@pytest.mark.parametrize("detector_kind", ["disk", "rect"])
def test_oam_cross_consistency_and_basis_independent_spectrum(
    detector_kind: str,
) -> None:
    omega = 2.0
    lambda_1 = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    w0 = 4.0 * lambda_1
    z_r = (math.pi * w0**2) / lambda_1
    dist = 3.0 * z_r
    w_det = w0 * math.sqrt(1.0 + (dist / z_r) ** 2)

    if detector_kind == "disk":
        geom = DiskDetector(
            radius=4.5 * w_det,
            num_radial=48,
            num_azimuthal=64,
            radial_sampling="gauss-legendre",
        )
    else:
        geom = RectDetector(
            width=9.5 * w_det,
            height=9.5 * w_det,
            grid_size_x=96,
            grid_size_y=96,
        )
    grid = geom.build_grid(distance=dist, direction=-1)

    # Mix l=+2 (60%) and l=-1 (40%) -> <l> = 0.6*2 + 0.4*(-1) = +0.8
    modes = [
        (0, 2, math.sqrt(0.6) + 0.0j, 0.0j),
        (1, -1, 0.0j, math.sqrt(0.4) * 1j),
    ]
    field, _, _, _ = _make_paraxial_lg_field(
        grid, omega, modes, w0=w0, z_prop=dist, include_gouy=False
    )

    l_vals, azim_p = compute_azimuthal_oam_spectrum(grid, field, omega, l_max=4)
    l_list = l_vals.tolist()
    assert azim_p[l_list.index(2)] == pytest.approx(0.6, abs=5e-4)
    assert azim_p[l_list.index(-1)] == pytest.approx(0.4, abs=5e-4)

    report = verify_lg_hypothesis(
        grid, field, omega, target_p=0, target_l=2, p_max=4, l_max=4
    )
    assert report.decomposition.oam_per_photon_lg == pytest.approx(0.8, abs=1e-4)
    if detector_kind == "disk":
        assert report.oam_per_photon_direct_lab == pytest.approx(0.8, abs=1e-4)
        assert report.oam_discrepancy < 1e-4
    else:
        assert report.oam_per_photon_direct_lab == pytest.approx(0.8, abs=1e-2)
        assert report.oam_discrepancy < 1e-2


def test_azimuthal_spectrum_extreme_coordinate_and_amplitude_scaling() -> None:
    omega = 1.9
    lambda_1 = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    w0 = 2.5e3 * lambda_1
    z_r = (math.pi * w0**2) / lambda_1
    dist = 14.0 * z_r  # ~1.2e11 a.u., matching multi-meter far-field placement
    w_det = w0 * math.sqrt(1.0 + (dist / z_r) ** 2)
    grid = RectDetector(
        width=6.0 * w_det, height=6.0 * w_det, grid_size_x=48, grid_size_y=48
    ).build_grid(distance=dist, direction=-1)
    field, _, _, _ = _make_paraxial_lg_field(
        grid,
        omega,
        [(0, -2, 1e-11 + 0.0j, 0.0j)],
        w0=w0,
        z_prop=dist,
        include_gouy=False,
    )
    l_vals, azim_p = compute_azimuthal_oam_spectrum(grid, field, omega, l_max=4)
    assert azim_p[l_vals.tolist().index(-2)] == pytest.approx(1.0, abs=1e-2)


def test_multiplane_gouy_phase_invariance() -> None:
    omega = 1.8
    lambda_1 = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    w0 = 5.0 * lambda_1
    z_r = (math.pi * w0**2) / lambda_1

    # Plane 1 in Fresnel zone, Plane 2 near Rayleigh transition, Plane 3 in far field
    distances = [0.5 * z_r, 2.0 * z_r, 10.0 * z_r]

    # 1. Distinct-l superposition with unsupervised per-plane fitting
    distinct_modes = [
        (0, 1, 0.85 + 0.0j, 0.0j),
        (1, -2, 0.45 * np.exp(0.3j), 0.0j),
        (0, 3, 0.25 * np.exp(-0.8j), 0.0j),
    ]
    decomps_opt = []
    for dist in distances:
        w_det = w0 * math.sqrt(1.0 + (dist / z_r) ** 2)
        grid = DiskDetector(
            radius=4.5 * w_det,
            num_radial=48,
            num_azimuthal=64,
            radial_sampling="gauss-legendre",
        ).build_grid(distance=dist, direction=-1)
        field, _, _, _ = _make_paraxial_lg_field(
            grid, omega, distinct_modes, w0=w0, z_prop=dist, include_gouy=True
        )
        decomps_opt.append(
            decompose_lg_modes(
                grid, field, omega, p_max=4, l_max=4, fit_method="optimize"
            )
        )

    multi_opt = verify_multiplane_gouy_invariance(decomps_opt)
    assert multi_opt.gouy_test_applicable is True
    assert multi_opt.max_modal_power_drift < 1e-6
    assert multi_opt.source_waist_rel_spread < 1e-4
    assert multi_opt.max_gouy_phase_error_rad is not None
    assert multi_opt.max_gouy_phase_error_rad < 1e-4
    assert multi_opt.invariance_passed is True

    # 2. Same-l coherent radial breather evaluated on a shared propagating Gaussian family
    breather_modes = [
        (0, 1, 0.85 + 0.0j, 0.0j),
        (1, 1, 0.45 * np.exp(0.3j), 0.0j),
        (0, 3, 0.25 * np.exp(-0.8j), 0.0j),
    ]
    decomps_breather = []
    for dist in distances:
        w_det = w0 * math.sqrt(1.0 + (dist / z_r) ** 2)
        grid = DiskDetector(
            radius=4.5 * w_det,
            num_radial=48,
            num_azimuthal=64,
            radial_sampling="gauss-legendre",
        ).build_grid(distance=dist, direction=-1)
        field, _, curv_inv, psi_g = _make_paraxial_lg_field(
            grid, omega, breather_modes, w0=w0, z_prop=dist, include_gouy=True
        )
        shared_bp = LGBeamParameters(
            waist=w_det,
            curvature_inv=curv_inv,
            residual_curvature_inv=curv_inv - 1.0 / dist,
            curvature_radius=1.0 / curv_inv,
            center_x=0.0,
            center_y=0.0,
            source_waist=w0,
            source_rayleigh_range=z_r,
            waist_axial_offset=0.0,
            gouy_phase_rad=psi_g,
            method="exact",
            phase_reference="spherical-subtracted",
        )
        decomps_breather.append(
            decompose_lg_modes(
                grid, field, omega, beam_params=shared_bp, p_max=4, l_max=4
            )
        )

    multi_breather = verify_multiplane_gouy_invariance(decomps_breather)
    assert multi_breather.gouy_test_applicable is True
    assert multi_breather.max_modal_power_drift < 1e-6
    assert multi_breather.max_gouy_phase_error_rad is not None
    assert multi_breather.max_gouy_phase_error_rad < 1e-4
    assert multi_breather.invariance_passed is True

    # 3. Single-mode graceful fallback (unsupervised)
    single_decomps = []
    for dist in distances[:2]:
        w_det = w0 * math.sqrt(1.0 + (dist / z_r) ** 2)
        grid = DiskDetector(
            radius=4.5 * w_det,
            num_radial=40,
            num_azimuthal=48,
            radial_sampling="gauss-legendre",
        ).build_grid(distance=dist, direction=-1)
        field, _, _, _ = _make_paraxial_lg_field(
            grid,
            omega,
            [(0, 1, 1.0 + 0.0j, 0.0j)],
            w0=w0,
            z_prop=dist,
            include_gouy=True,
        )
        single_decomps.append(
            decompose_lg_modes(
                grid,
                field,
                omega,
                p_max=3,
                l_max=3,
                target_p=0,
                target_l=1,
                fit_method="optimize",
            )
        )
    single_multi = verify_multiplane_gouy_invariance(single_decomps)
    assert single_multi.gouy_test_applicable is False
    assert single_multi.source_waist_rel_spread < 1e-4
    assert single_multi.max_gouy_phase_error_rad is None
    assert single_multi.invariance_passed is True


def test_plotting_lg_modes_smoke() -> None:
    omega = 1.5
    lambda_1 = (2.0 * math.pi * SPEED_OF_LIGHT) / omega
    w0 = 4.0 * lambda_1
    z_r = (math.pi * w0**2) / lambda_1
    modes = [(0, 1, 0.9 + 0.0j, 0.0j), (1, 1, 0.4 * np.exp(0.5j), 0.0j)]

    decomps = []
    last_grid = None
    last_field = None
    for dist in (1.5 * z_r, 6.0 * z_r):
        w_det = w0 * math.sqrt(1.0 + (dist / z_r) ** 2)
        geom = DiskDetector(
            radius=4.0 * w_det,
            num_radial=24,
            num_azimuthal=32,
            radial_sampling="gauss-legendre",
        )
        grid = geom.build_grid(distance=dist, direction=-1)
        field, _, _, _ = _make_paraxial_lg_field(
            grid, omega, modes, w0=w0, z_prop=dist, include_gouy=True
        )
        decomps.append(decompose_lg_modes(grid, field, omega, p_max=3, l_max=3))
        last_grid = grid
        last_field = field

    assert last_grid is not None and last_field is not None
    multi = verify_multiplane_gouy_invariance(decomps)

    clean_style = PlotStyle(
        show_titles=False,
        show_axis_labels=False,
        show_colorbar=False,
        show_grid=False,
        show_legend=False,
        show_ticks=False,
    )
    for st in (PlotStyle(), clean_style):
        f1 = plt.figure()
        plot_lg_modal_spectrum(f1, decomps[-1], target_mode=(0, 1), style=st)
        assert len(f1.axes) >= 2
        plt.close(f1)

        f2 = plt.figure()
        plot_lg_field_reconstruction(
            f2,
            last_grid.local_coords_2d,
            last_field,
            decomps[-1],
            laser_wavelength=lambda_1,
            detector_parameters=last_grid.parameters,
            style=st,
        )
        assert len(f2.axes) >= 6
        plt.close(f2)

        f3 = plt.figure()
        plot_lg_multiplane_invariance(f3, multi, style=st)
        assert len(f3.axes) == 2
        plt.close(f3)


def test_run_store_and_cli_lg_modes_integration(tmp_path: Path) -> None:
    u = LaserUnits.ti_sapphire()
    beam = make_lg_beam(
        p=0,
        l=1,
        a_0=0.05,
        waist_lambda=8.0,
        omega=DEFAULT_LASER_FREQUENCY,
        polarization=Polarizations.LINEAR_X.value,
    )
    gamma = 2.0
    scaling = compute_paraxial_scaling(beam, gamma)
    omega_1 = scaling.omega_1
    z_r1 = scaling.rayleigh_range_1

    def _create_plane_run(tag: str, dist: float) -> Path:
        w_det = scaling.beam_radius_at(dist)
        geom = DiskDetector(
            radius=4.0 * w_det,
            num_radial=32,
            num_azimuthal=48,
            radial_sampling="gauss-legendre",
        )
        placement = FixedPlacement(
            geometry=geom, distance=dist, reflection_angle=0.0, direction=-1
        )
        cfg = SimulationConfig(
            name="lg_synthetic_test",
            fields=LaserPulse(beam=beam, envelope=ConstantEnvelope()),
            target=Target(geometry=SingleElectronGeometry(), momentum=AtRest()),
            stepper=LabTimeRK4(),
            time=TimeGrid(start_time=0.0, end_time=u.T_0, time_step=u.T_0 / 20.0),
            observables=(Detector2D(placement=placement, frequency=omega_1),),
            run=RunConfig(run_tag=tag, runs_root=tmp_path),
        )
        resolved_cfg, ctx = cfg.resolve()
        # Override nominal kinematics with gamma=2 scaling for synthetic check
        kin = compute_simulation_kinematics(resolved_cfg.fields, resolved_cfg.target)
        _ = ctx, kin
        store = RunStore.create(
            "lg_synthetic_test",
            datetime.now(UTC),
            run_tag=tag,
            runs_root=tmp_path,
        )
        # Patch momentum nominal gamma in config payload to match gamma=2
        cfg_gamma2 = replace(
            resolved_cfg,
            target=Target(
                geometry=SingleElectronGeometry(),
                momentum=MonoenergeticBeam(gamma=gamma),
            ),
        )
        cfg_gamma2_res, ctx2 = cfg_gamma2.resolve()
        store.save_config(
            {
                "schema_version": 2,
                "config": to_json_compatible(cfg_gamma2_res),
                "kinematics": to_json_compatible(ctx2.kinematics),
                "metadata": {},
            }
        )
        grid = geom.build_grid(distance=dist, reflection_angle=0.0, direction=-1)
        field, _, _, _ = _make_paraxial_lg_field(
            grid,
            omega_1,
            [(0, 1, 0.75 + 0.0j, 0.0j), (2, 1, 0.65 * np.exp(0.4j), 0.0j)],
            w0=scaling.waist_0,
            z_prop=dist,
            include_gouy=True,
        )
        dL_z = geom.compute_oam_spectral_density(grid, field, omega_1)
        store.save_observable(
            "detector_2d",
            lab_positions=grid.lab_positions_flat,
            local_coords_2d=grid.local_coords_2d,
            area_weights_2d=grid.area_weights_2d,
            normal_lab=grid.normal_lab,
            normal_local=grid.normal_local,
            electric_field=field,
            magnetic_field=field,
            dL_z=dL_z,
            frequency=np.asarray(omega_1, dtype=np.float64),
            distance=np.asarray(dist, dtype=np.float64),
            reflection_angle=np.asarray(0.0, dtype=np.float64),
            direction=np.asarray(-1, dtype=np.int64),
        )
        return store.root

    run_near = _create_plane_run("near", 1.5 * z_r1)
    run_far = _create_plane_run("far", 8.0 * z_r1)

    report_near = analyze_run_lg_modes(RunStore.open(run_near), save=True)
    assert report_near.classification == "clean_radial_superposition"
    assert (run_near / "summaries" / "lg_decomposition.json").is_file()
    assert (run_near / "observables" / "lg_modes.npz").is_file()

    # Check NPZ reloads cleanly with allow_pickle=False
    loaded = RunStore.open(run_near).load_observable("lg_modes")
    assert loaded["power_fraction_total"].shape == (9, 13)

    runner = CliRunner()
    res_analyze = runner.invoke(
        edsim_app,
        [
            "analyze",
            str(run_near),
            "--lg-modes",
            "--lg-p-max",
            "4",
            "--lg-l-max",
            "4",
            "--compare-plane",
            str(run_far),
        ],
    )
    assert res_analyze.exit_code == 0, res_analyze.output
    assert (run_near / "summaries" / "lg_multiplane.json").is_file()
    assert (run_near / "plots" / "lg_multiplane_invariance.pdf").is_file()
    multi_json = json.loads((run_near / "summaries" / "lg_multiplane.json").read_text())
    assert multi_json["invariance_passed"] is True
    assert multi_json["gouy_test_applicable"] is True

    res_plot = runner.invoke(
        edsim_app,
        ["plot", str(run_near), "--lg-modes", "--formats", "png"],
    )
    assert res_plot.exit_code == 0, res_plot.output
    assert (run_near / "plots" / "lg_modal_spectrum.png").is_file()
    assert (run_near / "plots" / "lg_field_reconstruction.png").is_file()

    # Also verify --no-lg-spherical-correction CLI toggle on analyze and plot
    res_planar_analyze = runner.invoke(
        edsim_app,
        [
            "analyze",
            str(run_near),
            "--lg-modes",
            "--no-lg-spherical-correction",
            "--lg-p-max",
            "4",
            "--lg-l-max",
            "4",
        ],
    )
    assert res_planar_analyze.exit_code == 0, res_planar_analyze.output
    planar_json = json.loads(
        (run_near / "summaries" / "lg_decomposition.json").read_text()
    )
    assert planar_json["decomposition"]["phase_reference"] == "planar"

    res_planar_plot = runner.invoke(
        edsim_app,
        [
            "plot",
            str(run_near),
            "--lg-modes",
            "--no-lg-spherical-correction",
            "--force",
            "--formats",
            "png",
        ],
    )
    assert res_planar_plot.exit_code == 0, res_planar_plot.output
    planar_plot_json = json.loads(
        (run_near / "summaries" / "lg_decomposition.json").read_text()
    )
    assert planar_plot_json["decomposition"]["phase_reference"] == "planar"

    # Also verify compare_runs_multiplane_lg_modes API directly
    reports, multi_obj = compare_runs_multiplane_lg_modes(
        [run_near, run_far], p_max=4, l_max=4
    )
    assert len(reports) == 2
    assert multi_obj.invariance_passed is True


def test_spherical_correction_vs_planar_shifted_z0() -> None:
    """Measures spherical-subtracted vs. planar LG decomposition accuracy on an
    exact spherical-wavefront LG field originating at axial waist offset ``z_0``.

    For a source at ``z_0`` observed on a flat detector at ``z = d``, the exact
    retarded phase contains a quartic spherical term ``-k_1 r^4 / (8 (d - z_0)^3)``.
    Subtracting the origin-centered spherical carrier leaves only the differential
    quartic error, which is strictly smaller than the unsubtracted planar error
    whenever ``|z_0| / d < ~1/3``, and over-corrects only for extreme offsets.
    """
    omega = 1.5
    k_1 = omega / SPEED_OF_LIGHT
    lambda_1 = (2.0 * math.pi) / k_1
    w0 = 3.0 * lambda_1
    z_r = (math.pi * w0**2) / lambda_1
    dist = 10.0 * z_r

    def _run_case(z0: float) -> tuple[float, float, float, float, float]:
        z_prop = dist - z0
        w_det = w0 * math.sqrt(1.0 + (z_prop / z_r) ** 2)
        curv_true = z_prop / (z_prop**2 + z_r**2)
        curv_res_true = curv_true - (1.0 / z_prop)

        grid = DiskDetector(
            radius=4.5 * w_det,
            num_radial=48,
            num_azimuthal=64,
            radial_sampling="gauss-legendre",
        ).build_grid(distance=dist, direction=-1)

        x = grid.local_coords_2d[..., 0]
        y = grid.local_coords_2d[..., 1]
        r_sq = np.square(x) + np.square(y)
        # Exact spherical wavefront from axial source at z_0 + paraxial residual curvature
        delta_r_z0 = r_sq / (np.sqrt(z_prop**2 + r_sq) + z_prop)
        psi_base = eval_lg_mode_2d(
            x,
            y,
            w_det,
            p=0,
            l=1,
            wave_number=k_1,
            curvature_inv=curv_res_true,
        )
        field = np.zeros((*grid.grid_shape, 3), dtype=np.complex128)
        field[..., 0] = psi_base * np.exp(1j * k_1 * delta_r_z0)

        dec_sph = decompose_lg_modes(
            grid,
            field,
            omega,
            p_max=5,
            l_max=3,
            target_p=0,
            target_l=1,
            fit_method="optimize",
            phase_reference="spherical-subtracted",
        )
        dec_pln = decompose_lg_modes(
            grid,
            field,
            omega,
            p_max=5,
            l_max=3,
            target_p=0,
            target_l=1,
            fit_method="optimize",
            phase_reference="planar",
        )
        p0_s = dec_sph.p_values.tolist().index(0)
        l1_s = dec_sph.l_values.tolist().index(1)
        return (
            dec_sph.complex_l2_residual,
            dec_pln.complex_l2_residual,
            float(dec_sph.power_fraction_total[p0_s, l1_s]),
            float(dec_pln.power_fraction_total[p0_s, l1_s]),
            dec_sph.beam_params.waist_axial_offset,
        )

    # 1. Source at origin (z_0 = 0): spherical-subtracted is exact; planar has r^4 error
    err_s0, err_p0, pur_s0, pur_p0, z0_rec0 = _run_case(0.0)
    assert err_s0 < 1e-6
    assert err_p0 > 5e-5
    assert err_s0 < 1e-4 * err_p0
    assert pur_s0 > 0.999999
    assert pur_s0 > pur_p0
    assert abs(z0_rec0) < 1e-3 * z_r

    # 2. Realistic moderate shift (z_0 = 0.05 * d = 0.5 * z_R): spherical-subtracted still wins
    z0_mod = 0.05 * dist
    err_sm, err_pm, pur_sm, pur_pm, z0_recm = _run_case(z0_mod)
    assert err_sm < err_pm
    assert pur_sm > pur_pm
    assert abs(z0_recm - z0_mod) < 0.05 * z_r

    # 3. Extreme shift (z_0 = -0.5 * d = -5 * z_R, |z_0|/d > 1/3): origin subtraction over-corrects
    z0_ext = -0.5 * dist
    err_se, err_pe, pur_se, pur_pe, _ = _run_case(z0_ext)
    assert err_se > err_pe
    assert pur_se < pur_pe
