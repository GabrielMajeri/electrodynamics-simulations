"""Tests for unified ``SimulationEngine``, composable observables, and ``RunStore``."""

import math
from pathlib import Path

import numpy as np
import pytest

from electrodynamics.analysis.angular_momentum import compute_extended_oam_summary
from electrodynamics.constants import ELECTRON_MASS as m_e
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.detectors import (
    AutoPlacement,
    DiskDetector,
    FixedPlacement,
    RectDetector,
)
from electrodynamics.dynamics import (
    LabTimeRK4,
    ProperTimeRK4,
    compute_relativistic_reflection_parameters,
)
from electrodynamics.engine import (
    BeamOAMHistory,
    Detector2D,
    DetectorMultifreq,
    LarmorEnergy,
    LaserUnits,
    PointSpectrum,
    RadialSpectrum,
    RunConfig,
    SimulationConfig,
    SimulationEngine,
    Snapshots,
    TimeGrid,
    TrajectoryRecorder,
)
from electrodynamics.io import RunStore, from_json_compatible, to_json_compatible
from electrodynamics.optics import (
    CosineSquaredPulse,
    FieldSuperposition,
    FlatTopGaussianPulse,
    GaussianBeam,
    GaussianPulse,
    LaguerreGaussBeam,
    LaserPulse,
    Polarizations,
)
from electrodynamics.targets import (
    AtRest,
    DiskGeometry,
    MonoenergeticBeam,
    NanofiberGeometry,
    SingleElectronGeometry,
    Target,
    ThinSheetGeometry,
)


def _assert_mass_shell(momenta: np.ndarray) -> None:
    inv_sq = momenta[..., 0] ** 2 - np.sum(momenta[..., 1:4] ** 2, axis=-1)
    np.testing.assert_allclose(inv_sq, (m_e * c) ** 2, rtol=1e-11)


def test_flying_mirror_engine_and_runstore(jax_config, tmp_path: Path) -> None:
    u = LaserUnits.ti_sapphire()
    a_0 = 0.1
    gamma = 2.0
    theta_in = math.radians(30.0)
    waist = 6.25 * u.lambda_0
    sheet_r = 16.0 * u.lambda_0
    n_e = 16
    batch_size = 16
    dt = u.T_0 / 150
    t_end = 6.0 * dt

    _, theta_re, doppler, _ = compute_relativistic_reflection_parameters(
        gamma, theta_in
    )
    omega_1 = u.omega_0 * doppler
    det_dist = 5000.0 * u.lambda_0
    det_r = 50.0 * u.lambda_0

    pulse = LaserPulse(
        beam=LaguerreGaussBeam.from_a0(
            u.omega_0,
            a_0,
            Polarizations.LINEAR_X.value,
            waist_radius=waist,
            radial_index=0,
            azimuthal_index=1,
        ),
        envelope=GaussianPulse(phi_0=4.0 * u.T_0, tau_0=8.0 * u.T_0),
        incidence_angle=theta_in,
    )
    det_geom = DiskDetector(
        radius=det_r, num_radial=8, num_azimuthal=16, radial_sampling="gauss-legendre"
    )
    placement = FixedPlacement(
        geometry=det_geom, distance=det_dist, reflection_angle=theta_re, direction=-1
    )
    spec_pos = (det_dist * math.sin(theta_re), 0.0, -det_dist * math.cos(theta_re))

    cfg = SimulationConfig(
        name="test_fm",
        fields=pulse,
        target=Target(
            geometry=ThinSheetGeometry(
                radius=sheet_r,
                num_particles=n_e,
                z_center=20.0 * u.lambda_0,
                sampling="polar-grid",
            ),
            momentum=MonoenergeticBeam(gamma=gamma),
        ),
        stepper=LabTimeRK4(),
        time=TimeGrid(start_time=0.0, end_time=t_end, time_step=dt),
        observables=(
            Detector2D(placement=placement, frequency=omega_1, record_incoherent=True),
            DetectorMultifreq(
                placement=placement,
                central_frequency=omega_1,
                bandwidth_fraction=0.6,
                num_frequencies=4,
            ),
            PointSpectrum(
                position=spec_pos,
                central_frequency=omega_1,
                window_fraction=0.4,
                num_frequencies=8,
            ),
            LarmorEnergy(),
            RadialSpectrum(
                num_angles=6,
                num_frequencies=5,
                distance=det_dist,
                max_radius=det_r,
                reflection_angle=theta_re,
            ),
        ),
        run=RunConfig(
            batch_size=batch_size, seed=42, runs_root=tmp_path, overwrite=True
        ),
    )
    res = SimulationEngine.run(cfg, save=True)

    _assert_mass_shell(res.final_momenta)
    assert res.observables["detector_2d"]["electric_field"].shape == (8, 16, 3)
    assert res.observables["detector_2d"]["incoherent_intensity"].shape == (8, 16)
    assert res.observables["detector_multifreq"]["electric_field"].shape == (
        8,
        16,
        4,
        3,
    )
    assert res.observables["spectrum"]["electric_field"].shape == (8, 3)
    assert res.observables["larmor"]["energy_per_particle"].shape == (n_e,)
    assert res.observables["radial_spectrum"]["d2N_domega_dOmega"].shape == (6, 5)
    assert np.all(np.isfinite(res.observables["detector_2d"]["electric_field"]))

    assert res.run_store is not None
    store = RunStore.open(res.run_store.root)
    loaded_cfg = from_json_compatible(store.load_config()["config"])
    assert loaded_cfg == res.config
    for obs_name in (
        "particles",
        "detector_2d",
        "detector_multifreq",
        "spectrum",
        "larmor",
        "radial_spectrum",
    ):
        assert store.has_observable(obs_name)
    assert store.has_summary("energy")
    assert store.has_summary("regime")

    ext_summary = compute_extended_oam_summary(store)
    assert store.has_summary("extended_oam")
    assert ext_summary["noncollinearity_angle_deg"] > 0.0


@pytest.mark.slow
def test_proper_time_oam_transfer_engine(jax_config) -> None:
    u = LaserUnits.ti_sapphire()
    pulse = LaserPulse(
        beam=LaguerreGaussBeam.from_a0(
            u.omega_0,
            0.1,
            Polarizations.RIGHT_CIRCULAR.value,
            waist_radius=75.0 * u.lambda_0,
            radial_index=2,
            azimuthal_index=-2,
        ),
        envelope=FlatTopGaussianPulse(
            phi_0=5.0 * u.T_0, tau_0=2.0 * u.T_0, peak_duration_periods=2
        ),
    )
    det_geom = RectDetector(width=1000.0, height=1000.0, grid_size_x=4, grid_size_y=4)
    placement = FixedPlacement(
        geometry=det_geom, distance=25_000.0 * u.lambda_0, reflection_angle=0.0
    )

    cfg = SimulationConfig(
        name="test_oam",
        fields=pulse,
        target=Target(
            geometry=DiskGeometry(radius=100.0 * u.lambda_0, num_particles=8),
            momentum=MonoenergeticBeam(gamma=1.5),
        ),
        stepper=ProperTimeRK4(),
        time=TimeGrid(
            start_time=0.0, end_time=10.0, time_step=2.0, include_endpoint=True
        ),
        observables=(
            Detector2D(
                placement=placement, frequency=2.0 * u.omega_0, record_incoherent=True
            ),
            PointSpectrum(
                position=(0.0, 0.0, -25_000.0 * u.lambda_0),
                central_frequency=2.0 * u.omega_0,
                window_fraction=0.2,
                num_frequencies=8,
            ),
            LarmorEnergy(),
        ),
        run=RunConfig(batch_size=8, seed=42),
    )
    res = SimulationEngine.run(cfg, save=False)
    _assert_mass_shell(res.final_momenta)
    assert res.observables["detector_2d"]["electric_field"].shape == (4, 4, 3)
    assert res.observables["detector_2d"]["incoherent_intensity"].shape == (4, 4)
    assert res.observables["spectrum"]["electric_field"].shape == (8, 3)
    assert np.all(res.observables["larmor"]["energy_per_particle"] >= 0.0)


@pytest.mark.slow
def test_snapshots_two_pulse_and_composability(jax_config) -> None:
    u = LaserUnits.ti_sapphire()
    dt = u.T_0 / 100
    drive = LaserPulse(
        beam=LaguerreGaussBeam.from_a0(
            u.omega_0, 10.0, Polarizations.LEFT_CIRCULAR.value, 3.0 * u.lambda_0, 0, 1
        ),
        envelope=CosineSquaredPulse(phi_0=-5.0 * u.T_0, tau_0=5.0 * u.T_0),
    )
    probe = LaserPulse(
        beam=GaussianBeam.from_a0(
            u.omega_0, 0.5, Polarizations.LINEAR_X.value, 5.0 * u.lambda_0
        ),
        envelope=GaussianPulse(phi_0=2.0 * u.T_0 - 1.0 * u.T_0, tau_0=2.0 * u.T_0),
        direction=-1,
        focal_position=1.0 * u.lambda_0,
    )
    det = FixedPlacement(
        geometry=RectDetector(
            width=10.0 * u.lambda_0,
            height=10.0 * u.lambda_0,
            grid_size_x=4,
            grid_size_y=4,
        ),
        distance=50.0 * u.lambda_0,
        reflection_angle=0.0,
        direction=1,
    )

    base_cfg = SimulationConfig(
        name="test_comp",
        fields=FieldSuperposition((drive, probe)),
        target=Target(
            geometry=NanofiberGeometry(
                radius=0.5 * u.lambda_0, length=2.0 * u.lambda_0, num_particles=8
            ),
            momentum=AtRest(),
        ),
        stepper=LabTimeRK4(),
        time=TimeGrid(start_time=0.0, end_time=10.0 * dt, time_step=dt),
        observables=(
            Detector2D(placement=det, frequency=2.0 * u.omega_0, start_time=4.0 * dt),
            BeamOAMHistory(),
        ),
        run=RunConfig(batch_size=4, seed=7),
    )

    res_no_snap = SimulationEngine.run(base_cfg, save=False)
    res_with_snap = SimulationEngine.run(
        SimulationConfig(
            name="test_comp_snap",
            fields=base_cfg.fields,
            target=base_cfg.target,
            stepper=base_cfg.stepper,
            time=base_cfg.time,
            observables=(*base_cfg.observables, Snapshots(times=(4.0 * dt, 7.0 * dt))),
            run=base_cfg.run,
        ),
        save=False,
    )
    np.testing.assert_allclose(
        res_no_snap.final_positions, res_with_snap.final_positions, rtol=1e-13
    )
    np.testing.assert_allclose(
        res_no_snap.final_momenta, res_with_snap.final_momenta, rtol=1e-13
    )
    np.testing.assert_allclose(
        res_no_snap.observables["detector_2d"]["electric_field"],
        res_with_snap.observables["detector_2d"]["electric_field"],
        rtol=1e-12,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        res_no_snap.observables["oam_history"]["total_lz"],
        res_with_snap.observables["oam_history"]["total_lz"],
        rtol=1e-13,
    )
    assert res_with_snap.observables["snapshots"]["positions"].shape == (2, 8, 4)

    res_det_only = SimulationEngine.run(
        SimulationConfig(
            name="test_det_only",
            fields=base_cfg.fields,
            target=base_cfg.target,
            stepper=base_cfg.stepper,
            time=base_cfg.time,
            observables=(base_cfg.observables[0],),
            run=base_cfg.run,
        ),
        save=False,
    )
    np.testing.assert_allclose(
        res_det_only.observables["detector_2d"]["electric_field"],
        res_no_snap.observables["detector_2d"]["electric_field"],
        rtol=1e-13,
    )


def test_single_electron_trajectory_and_auto_placement_serialization(
    jax_config,
) -> None:
    u = LaserUnits.ti_sapphire()
    cfg = SimulationConfig(
        name="test_single",
        fields=LaserPulse(
            beam=LaguerreGaussBeam.from_a0(
                u.omega_0,
                0.1,
                Polarizations.RIGHT_CIRCULAR.value,
                75.0 * u.lambda_0,
                2,
                -2,
            ),
            envelope=FlatTopGaussianPulse(
                phi_0=5.0 * u.T_0, tau_0=2.0 * u.T_0, peak_duration_periods=1
            ),
        ),
        target=Target(
            geometry=SingleElectronGeometry(position=(100.0, -50.0, 0.0)),
            momentum=AtRest(),
        ),
        stepper=ProperTimeRK4(),
        time=TimeGrid(
            start_time=0.0, end_time=10.0, time_step=2.0, include_endpoint=True
        ),
        observables=(
            TrajectoryRecorder(observer_position=(0.0, 0.0, -25_000.0 * u.lambda_0)),
        ),
        run=RunConfig(batch_size=1, seed=42),
    )
    assert from_json_compatible(to_json_compatible(cfg)) == cfg

    auto_cfg = SimulationConfig(
        name="test_auto",
        fields=LaserPulse(
            beam=LaguerreGaussBeam.from_a0(
                u.omega_0, 0.05, Polarizations.LINEAR_X.value, 5.0 * u.lambda_0, 0, 1
            ),
            envelope=CosineSquaredPulse(phi_0=5.0 * u.T_0, tau_0=5.0 * u.T_0),
        ),
        target=Target(
            geometry=ThinSheetGeometry(radius=10.0 * u.lambda_0, num_particles=16),
            momentum=MonoenergeticBeam(gamma=2.0),
        ),
        stepper=LabTimeRK4(),
        time=TimeGrid(start_time=0.0, end_time=u.T_0, time_step=u.T_0 / 20),
        observables=(Detector2D(placement=AutoPlacement(shape="disk")),),
    )
    resolved, _ = auto_cfg.resolve()

    first_observable = resolved.observables[0]
    assert isinstance(first_observable, Detector2D)

    detector_placement = first_observable.placement
    assert isinstance(detector_placement, FixedPlacement)

    assert from_json_compatible(to_json_compatible(auto_cfg)) == auto_cfg

    res = SimulationEngine.run(cfg, save=False)
    traj = res.observables["trajectory"]
    assert traj["positions"].shape == (6, 4)
    assert traj["momenta"].shape == (6, 4)
    assert traj["oscillatory_kernel_exponents"].shape == (6,)
    assert traj["electric_field_multipliers"].shape == (6, 3)
