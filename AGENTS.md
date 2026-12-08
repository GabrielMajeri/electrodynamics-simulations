# AGENTS.md

Operational guide for AI coding agents working in `electrodynamics-simulations` (Python 3.14+ / JAX relativistic electrodynamics and laser-electron OAM scattering).

## Commands

- **Install / sync environment** (pick one backend extra: `cpu`, `cu130`, `rocm`; use a login shell `bash -lc` when `uv` or `module` is not on `PATH`):
  `uv sync --extra cpu` (or `uv sync --extra cu130` for CUDA GPU nodes)
- **Run test suite**:
  `.venv/bin/pytest -v` (or `uv run pytest -v` when `uv` is on `PATH`); slow benchmarks/integration tests (`@pytest.mark.slow`) are deselected by default—pass `-m ""` to run the entire suite or `-m slow` for slow tests only
- **Run experiments via the unified `edsim` CLI**:
  - Inspect a config & analytical scaling/placement: `.venv/bin/edsim inspect configs/flying_mirror_chen2022.py`
  - Execute a simulation: `.venv/bin/edsim run configs/flying_mirror_chen2022.py --set run.tag=smoke`
  - Regenerate plots from a saved run directory: `.venv/bin/edsim plot runs/<experiment>/<tag> --extended-oam`
  - Run offline energy / OAM / regime analysis: `.venv/bin/edsim analyze runs/<experiment>/<tag> --extended-oam`
  - Equivalent module entrypoint: `.venv/bin/python -m electrodynamics --help`
- **Run standalone analysis / sweep scripts**:
  - `.venv/bin/python scripts/effective_laser_intensity.py --help`
  - `.venv/bin/python scripts/radiation_scaling_study.py --help`
- **Run on the Slurm GPU node** (requires CUDA extras and loading the CUDA module):
  `bash -lc "module load cuda/13.4.3 && srun --account=acc-c-fiz-26-004 --partition=gpu --gpus=2 .venv/bin/edsim run configs/flying_mirror_chen2022.py"`
  Running JAX on the login node without loading CUDA falls back to CPU (logging a `cuPTI` load warning).
  **Note**: unless told otherwise, it's recommended to always launch scripts on the GPU node, requesting no more than 2 GPUs.
- **Linting & type checking**:
  `.venv/bin/ruff check src/ scripts/ configs/ tests/` and `basedpyright` in `basic` mode (see `.vscode/settings.json`).

## Architecture & Boundaries

- Place reusable physics, optics, targets, detectors, dynamics, diagnostics, engine, I/O, plotting, and CLI modules in `src/electrodynamics/`:
  - `optics/` (`polarization.py`, `beams.py`, `pulses.py`, `fields.py`): `BeamProfile` (`PlaneWave`, `GaussianBeam`, `LaguerreGaussBeam`), `PulseEnvelope` (`ConstantEnvelope`, `GaussianPulse`, `CosineSquaredPulse`, `FlatTopGaussianPulse`), and `FieldSource` (`LaserPulse`, `FieldSuperposition`).
  - `targets/` (`geometries.py`, `momenta.py`, `bunch.py`): `TargetGeometry` (`SingleElectronGeometry`, `DiskGeometry`, `ThinSheetGeometry`, `BallGeometry`, `NanofiberGeometry`), `MomentumDistribution` (`AtRest`, `MonoenergeticBeam`), `Target`, and `ParticleBunch`.
  - `detectors/` (`geometries.py`, `grid.py`, `placement.py`): `DetectorGeometry` (`RectDetector`, `DiskDetector`), `RadialLineDetector`, `DetectorGrid`, `RadialLineGrid`, and `DetectorPlacement` (`FixedPlacement`, `AutoPlacement`).
  - `dynamics/` (`forces.py`, `integrators.py`, `radiation.py`): `ForceLaw` (`LorentzForce`), `Stepper` (`LabTimeRK4`, `ProperTimeRK4`), and Liénard–Wiechert scattered-field / Larmor kernels.
  - `analysis/` (`angular_momentum.py`, `energy.py`, `scaling.py`, `regime.py`, `effective_intensity.py`): OAM spectral density, Parseval/thin-sheet energy balance, cone scaling, 1D Hankel diffraction, regime validity checks, and disk intensity diagnostics.
  - `engine/` (`config.py`, `observables.py`, `runner.py`): `LaserUnits`, `TimeGrid`, `RunConfig`, `SimulationConfig`, `ObservableSpec`, and `SimulationEngine`.
  - `io/` (`serialization.py`, `run_store.py`): tagged JSON serialization and versioned `RunStore` directories.
  - `plotting/` (`style.py`, `detector.py`, `diagnostics.py`, `particles.py`, `spectra.py`, `scaling.py`, `auto.py`): figure styling, domain plotters, and `plot_run`.
  - `cli/` (`app.py`, `overrides.py`): unified `edsim` Typer CLI and Python config override loader.
- Store declarative Python experiment configs (`CONFIG: SimulationConfig`) in `configs/`. Keep `scripts/` strictly for standalone utilities (`effective_laser_intensity.py`, `radiation_scaling_study.py`).
- **Do not edit** `old_codes/` unless explicitly instructed; they are archived implementations.
- **Do not commit** simulation outputs in `runs/` or XLA caches in `jax_cache/`.

## Physics & Numerical Guardrails

Read [`docs/conventions.md`](docs/conventions.md) before touching any field, trajectory, detector, OAM, or energy calculation. Key non-obvious constraints:

- **Float64 is mandatory**: Always call `initialize_jax()` (from `electrodynamics.jax_runtime`) in runners/scripts and use the `jax_config` fixture in JAX tests (`jax_enable_x64 = True`). Float32 breaks retarded-time phase cancellation in `dynamics/radiation.py`.
- **Two distinct $\mathbf{B}$-field normalizations**:
  - `src/electrodynamics/optics/` (`beams.py` / `fields.py`) returns $\mathbf{B}_{\mathrm{beam}} = \mathbf{B}_{\mathrm{Gauss}} / c$ (matching `LorentzForce` without $1/c$).
  - `src/electrodynamics/dynamics/radiation.py` returns Gaussian-unit scattered Fourier fields with $|\tilde{\mathbf{B}}_{\mathrm{Gauss}}| = |\tilde{\mathbf{E}}|$. Never mix the two without explicit $c$ scaling.
- **Intentional beam normalization difference**: `LaguerreGaussBeam` includes $\sqrt{2\,p!/(p+|\ell|)!}$ ($\iint |u|^2 dA = \pi w_0^2 E_0^2$, matching Hu et al. 2018), whereas `GaussianBeam` omits $\sqrt{2}$ ($\iint |u|^2 dA = \frac{\pi}{2} w_0^2 E_0^2$). Do not change existing beam amplitudes; account for both in energy formulas.
- **OAM integration & sign**: Never use raw `np.sum` on `dL_z`; always integrate over detector area with `integrate_detector_oam_spectral_density`. Distinguish lab-frame $L_z$ (`propagation_sign=1`) from reflected beam-axis helicity (`propagation_sign=-1`) in `compute_oam_per_photon`.
- **Proper-time vs. lab-time Liénard-Wiechert flag**: Pair `ProperTimeRK4` with `is_lab_time=False` and `LabTimeRK4` with `is_lab_time=True` (handled consistently by `SimulationEngine`). Pass `initial_momentum` when particles start with nonzero drift to suppress boundary-window radiation.
- **JAX static typing & sharding**: Annotate compile-time config dataclasses/flags with `jdc.Static[...]`. Runners calling `iterate_sharded_particle_batches` (`src/electrodynamics/jax_runtime.py`) require `num_particles % batch_size == 0` and `batch_size % len(jax.devices()) == 0`.

## Code Style & Verification

- Target Python 3.14+ (`X | Y` unions, PEP 695 generics, `pathlib.Path`, Typer `Annotated` CLI options).
- After edits, run `.venv/bin/pytest -v` and verify physics changes against analytical invariants (4-momentum mass shell $u_0^2 - |\mathbf{u}|^2 = (m_e c)^2$, zero scattered field for constant velocity, exact OAM per photon, Parseval energy flux).

## Documentation

- [`docs/physics.md`](docs/physics.md) — Complete end-to-end theoretical and numerical formulation (beams, trajectories, Liénard–Wiechert fields, OAM, energy accounting, and thin-sheet mirror theory).
- [`docs/conventions.md`](docs/conventions.md) — Units, field normalizations, OAM sign conventions, and analytical benchmarks.
- [`docs/architecture.md`](docs/architecture.md) — Subpackage layout, `configs/` + `edsim` CLI, JAX sharding model, and `RunStore` layout.
