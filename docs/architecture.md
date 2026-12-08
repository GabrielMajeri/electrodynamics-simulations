# Codebase Architecture

This document describes the structure of `electrodynamics-simulations`, its modular subpackages under `src/electrodynamics/`, declarative Python experiment configs (`configs/`), the unified `edsim` CLI, and the JAX execution & `RunStore` model. For units and field conventions, see [`docs/conventions.md`](conventions.md).

---

## 1. Repository Layout

```text
electrodynamics-simulations/
├── src/electrodynamics/   # Polymorphic JAX/NumPy core framework & unified edsim CLI
├── configs/               # Declarative Python experiment configurations (CONFIG / build_config)
├── scripts/               # Standalone analytical & parameter-sweep scripts
├── tests/                 # Streamlined pytest contract, benchmark, engine, plotting, and CLI suite
├── docs/                  # Reference documentation (physics, conventions, limitations, architecture)
├── runs/                  # Gitignored RunStore outputs (config.json, observables/*.npz, summaries/*.json, plots/)
├── jax_cache/             # Gitignored persistent XLA/JAX JIT compilation cache
├── old_codes/             # Archived prototypes in C++, C#, Fortran, Haskell, Julia, Python, Rust (read-only)
```

---

## 2. Core Framework (`src/electrodynamics/`)

| Package / Module | Responsibility | Key Public Symbols |
| --- | --- | --- |
| [`constants.py`](../src/electrodynamics/constants.py) | Atomic unit constants & 2022 CODATA SI helpers | `SPEED_OF_LIGHT`, `ELECTRON_MASS`, `ELECTRON_CHARGE`, `DEFAULT_LASER_FREQUENCY`, `au_length_to_meters`, `au_energy_to_joules`, `au_energy_to_ev` |
| [`jax_runtime.py`](../src/electrodynamics/jax_runtime.py) | `float64` enforcement, persistent JIT cache, CPU/CUDA config, and particle batch sharding | `initialize_jax`, `iterate_sharded_particle_batches` |
| [`optics/`](../src/electrodynamics/optics/__init__.py) | Polymorphic spatial beams (`B_beam = B_Gauss / c`), temporal envelopes, Jones polarization, and composable pulses | `BeamProfile` (`PlaneWave`, `GaussianBeam`, `LaguerreGaussBeam`), `PulseEnvelope` (`ConstantEnvelope`, `GaussianPulse`, `CosineSquaredPulse`, `FlatTopGaussianPulse`), `FieldSource` (`LaserPulse`, `FieldSuperposition`), `Polarizations` |
| [`targets/`](../src/electrodynamics/targets/__init__.py) | Particle spatial geometry generators, relativistic momentum samplers, and `ParticleBunch` | `TargetGeometry` (`SingleElectronGeometry`, `DiskGeometry`, `ThinSheetGeometry`, `BallGeometry`, `NanofiberGeometry`), `MomentumDistribution` (`AtRest`, `MonoenergeticBeam`), `Target`, `ParticleBunch`, `to_position_four_vectors` |
| [`detectors/`](../src/electrodynamics/detectors/__init__.py) | Rectangular & polar disk detector grids, radial lines, local frame projection, and far-field placement | `DetectorGeometry` (`RectDetector`, `DiskDetector`), `RadialLineDetector`, `DetectorGrid`, `RadialLineGrid`, `DetectorPlacement` (`FixedPlacement`, `AutoPlacement`), `recommend_detector_placement`, `project_fields_to_detector_frame` |
| [`dynamics/`](../src/electrodynamics/dynamics/__init__.py) | Lorentz force law, lab/proper-time RK4 steppers, Liénard–Wiechert Fourier kernels, and Larmor power | `ForceLaw` (`LorentzForce`), `Stepper` (`LabTimeRK4`, `ProperTimeRK4`), `compute_relativistic_reflection_parameters`, `compute_doppler_shift_factor`, `compute_scattered_electric_and_magnetic_fields`, `compute_coherent_detector_fields_multifreq`, `compute_larmor_radiated_energy_step_source` |
| [`analysis/`](../src/electrodynamics/analysis/__init__.py) | OAM spectral density & Chen et al. non-collinearity, Parseval/thin-sheet energy balance, cone scaling, 1D Hankel diffraction, regime validity checks, and disk effective intensity | `compute_detector_oam_spectral_density`, `integrate_detector_oam_spectral_density`, `compute_oam_per_photon`, `compute_extended_oam_summary`, `compute_detector_total_energy`, `compute_incident_beam_energy`, `analyze_energy_transfer`, `compute_paraxial_scaling`, `compute_hankel_diffraction`, `measure_radiation_cone`, `check_regime_validity`, `analyze_disk_effective_intensity` |
| [`engine/`](../src/electrodynamics/engine/__init__.py) | Experiment configuration dataclasses, composable observables, and unified `SimulationEngine` | `LaserUnits`, `TimeGrid`, `RunConfig`, `SimulationConfig`, `SimulationKinematics`, `SimulationContext`, `ObservableSpec` (`PointSpectrum`, `Detector2D`, `DetectorMultifreq`, `RadialSpectrum`, `LarmorEnergy`, `BeamOAMHistory`, `Snapshots`, `TrajectoryRecorder`), `SimulationEngine`, `SimulationResult` |
| [`io/`](../src/electrodynamics/io/__init__.py) | Tagged JSON serialization (`__type__`) and versioned `RunStore` directories | `TaggedJSONEncoder`, `register_serializable`, `save_json`, `load_json`, `RunStore`, `prepare_run_directory`, `resolve_existing_run_directory` |
| [`plotting/`](../src/electrodynamics/plotting/__init__.py) | `PlotStyle` configuration, detector/particle/spectrum/scaling/diagnostic plotters, and `RunStore` auto-plotter | `PlotStyle`, `build_plot_style`, `save_figure`, `plot_run`, `plot_experimental_setup`, `plot_detector_radiation_and_oam`, `plot_radiation_scaling_sweep`, `plot_cone_radial_cross_section`, `plot_detector_placement_nomogram`, `plot_radial_spectrum_panels` |
| [`cli/`](../src/electrodynamics/cli/__init__.py) | Unified `edsim` Typer CLI (`inspect`, `run`, `plot`, `analyze`) and Python config `--set` overrides | `app`, `load_config_module`, `apply_overrides` |

---

## 3. Declarative Experiment Configs (`configs/`), `edsim` CLI & Standalone `scripts/`

Experiments are declared as Python modules exporting a `CONFIG: SimulationConfig` (or a `build_config() -> SimulationConfig` factory) under `configs/`:

| Config Preset | Physics / Purpose | Integrator | Key Observables |
| --- | --- | --- | --- |
| [`configs/flying_mirror_chen2022.py`](../configs/flying_mirror_chen2022.py) | Oblique LG beam reflection off a thin relativistic electron sheet (Chen et al. 2022) | `LabTimeRK4` | `Detector2D` (`AutoPlacement`), `DetectorMultifreq`, `PointSpectrum`, `LarmorEnergy`, `RadialSpectrum` |
| [`configs/flying_mirror_xray.py`](../configs/flying_mirror_xray.py) | Normal-incidence high-$\gamma$ flying-mirror X-ray OAM reflection on disk detector | `LabTimeRK4` | `Detector2D` (`AutoPlacement`, disk), `DetectorMultifreq`, `PointSpectrum`, `LarmorEnergy`, `RadialSpectrum` |
| [`configs/oam_transfer.py`](../configs/oam_transfer.py) | LG beam scattering off disk, thin-sheet, ball, or nanofiber electron bunches | `ProperTimeRK4` | `Detector2D` (`FixedPlacement`), `PointSpectrum`, `LarmorEnergy` |
| [`configs/doppler_shift.py`](../configs/doppler_shift.py) | Frequency spectrum around the relativistic Doppler-upshifted peak | `ProperTimeRK4` | `PointSpectrum` |
| [`configs/single_electron.py`](../configs/single_electron.py) | Single-electron trajectory and Liénard–Wiechert integrand diagnostics | `ProperTimeRK4` | `TrajectoryRecorder` |
| [`configs/nanofiber_hu2018.py`](../configs/nanofiber_hu2018.py) | Circular LG pulse generating helical/disk microbunches from a nanofiber (Hu et al. 2018) | `LabTimeRK4` | `Detector2D`, `PointSpectrum`, `BeamOAMHistory`, `Snapshots` |
| [`configs/two_stage_nanofiber_probe.py`](../configs/two_stage_nanofiber_probe.py) | Drive LG nanofiber bunching (`+z`) + counter-propagating probe collision (`-z`) via `FieldSuperposition` | `LabTimeRK4` | `Detector2D`, `PointSpectrum`, `BeamOAMHistory`, `Snapshots` |

All presets share a single CLI entrypoint (`edsim`, equivalent to `python -m electrodynamics`):

```bash
edsim inspect configs/flying_mirror_chen2022.py
edsim run configs/flying_mirror_chen2022.py --set run.tag=smoke --set target.geometry.num_particles=256
edsim plot runs/flying_mirror_chen2022/smoke --extended-oam
edsim analyze runs/flying_mirror_chen2022/smoke --extended-oam
```

Two specialized non-single-run utilities remain in `scripts/`:

- [`scripts/effective_laser_intensity.py`](../scripts/effective_laser_intensity.py): Purely analytical evaluation & visualization of disk overlap / effective laser amplitude across LG radial rings (no trajectory integration).
- [`scripts/radiation_scaling_study.py`](../scripts/radiation_scaling_study.py): Meta-parameter sweep driver across $\gamma$, $w_0$, $(p, \ell)$, $a_0$, $R_{\mathrm{det}}$, $R_b$, $L_z$, or `--sweep placement`, driving `SimulationEngine.run(..., save=False)` and generating scaling fits, cone cross-sections, nomograms, and JSON/CSV tables.

---

## 4. JAX Execution & Sharding Pattern

1. **Initialization**: [`initialize_jax()`](../src/electrodynamics/jax_runtime.py) enables 64-bit floating-point precision (`jax_enable_x64 = True`), configures the persistent JIT cache under `jax_cache/`, and sets CPU device count or CUDA environment flags (`NCCL_NVLS_ENABLE=0`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`).
2. **Static vs. Dynamic Compilation**: Domain configs (`BeamProfile`, `PulseEnvelope`, `FieldSource`, `Stepper`, and observable kernels) are passed to `@jdc.jit` / `@jax.shard_map` with compile-time parameters annotated as `jdc.Static[...]`.
3. **Batch & Multi-Device Sharding**: [`iterate_sharded_particle_batches()`](../src/electrodynamics/jax_runtime.py) splits particles into batches and distributes each batch across a 1D device mesh `("i",)` via `PartitionSpec("i", None)` and `jax.shard_map`. Configurations must satisfy:
   - `num_particles % batch_size == 0`
   - `batch_size % len(jax.devices()) == 0` (when `num_particles >= len(jax.devices())`, `RunConfig.resolve()` / `effective_batch_size` adapts appropriately)
4. **Interval Scan & Accumulator Fusion**: [`SimulationEngine`](../src/electrodynamics/engine/runner.py) partitions `TimeGrid` at requested `Snapshots` times, compiles one fused `jax.lax.scan` kernel per distinct step count, updates `(positions, momenta)`, accumulates per-particle and coherent observables across devices (`jax.lax.psum(..., "i")`), and merges results across batches on host.

---

## 5. Run Storage Layout (`RunStore`, Schema v2)

[`prepare_run_directory()`](../src/electrodynamics/io/run_store.py) creates run directories under:

- `runs/<experiment_name>/<run_tag>/` when `run.tag` is non-empty,
- `runs/<experiment_name>/<overwrite_tag>/` when `run.overwrite=True` (default `latest`),
- `runs/<experiment_name>/<YYYY-MM-DD_HH-MM-SS>/` (with optional `timestamp_suffix`) otherwise.

[`RunStore`](../src/electrodynamics/io/run_store.py) writes a uniform layout across all presets:

- `config.json`: Canonical JSON (`schema_version: 2`, serialized via [`TaggedJSONEncoder`](../src/electrodynamics/io/serialization.py) with `__type__` tags) holding the resolved `SimulationConfig`, `SimulationKinematics`, and run metadata.
- `observables/*.npz`: Saved NumPy archives per recorded observable (`particles.npz`, `detector_2d.npz`, `detector_multifreq.npz`, `spectrum.npz`, `radial_spectrum.npz`, `larmor.npz`, `beam_oam_history.npz`, `snapshots.npz`, `trajectory.npz`).
- `summaries/*.json`: Structured analytical outputs (`regime.json`, `energy.json`, and optional `extended_oam.json`).
- `plots/`: Rendered figures produced by `plot_run()` / `edsim plot`.
