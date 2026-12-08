# Numerical simulation of emitted radiation from accelerated charges in a laser field

## Description

This repository contains numerical codes for computing the angular momentum transferred to a bunch of charged particles (electrons) and the radiation scattered by them, when they are under the influence of a Laguerre-Gauss beam (from a laser, for example).

They are implemented in [Python](https://www.python.org/), using [JAX](https://docs.jax.dev/en/latest/) for high-performance numerical linear algebra (including GPU support; tested with both NVIDIA CUDA and AMD ROCm).

## Features

- Polymorphic analytic optics (`PlaneWave`, `GaussianBeam`, `LaguerreGaussBeam`) and temporal envelopes (`ConstantEnvelope`, `GaussianPulse`, `CosineSquaredPulse`, `FlatTopGaussianPulse`), composable via `FieldSuperposition`
- Configurable electron targets (`SingleElectronGeometry`, `DiskGeometry`, `ThinSheetGeometry`, `BallGeometry`, `NanofiberGeometry`) and momentum distributions (`AtRest`, `MonoenergeticBeam`)
- Relativistic proper-time (`ProperTimeRK4`) and lab-time (`LabTimeRK4`) trajectory integration
- Liénard–Wiechert scattered electric/magnetic Fourier fields (single- and multi-frequency kernels), OAM spectral density, Parseval energy accounting, cone scaling, and regime diagnostics
- Declarative Python experiment configs (`configs/*.py`) executed via a single `edsim` CLI (`inspect`, `run`, `plot`, `analyze`)

## Contents

- [`src/electrodynamics`](src/electrodynamics): Core simulation framework (`optics/`, `targets/`, `detectors/`, `dynamics/`, `analysis/`, `engine/`, `io/`, `plotting/`, `cli/`).
- [`configs`](configs): Declarative Python experiment definitions (`SimulationConfig`) for flying-mirror reflection, OAM transfer, Doppler shift, single-electron, nanofiber bunching, and two-stage pump–probe studies.
- [`scripts`](scripts): Standalone analytical and parameter-sweep tools (`effective_laser_intensity.py`, `radiation_scaling_study.py`).
- [`tests`](tests): Automated pytest unit, contract, benchmark, plotting, and CLI verification suite.
- [`docs`](docs): Reference documentation on physics formulation, conventions, limitations, and framework architecture.
- [`old_codes`](old_codes): Earlier prototypes in C++, C#, Fortran, Haskell, Julia, Python, and Rust (kept for reference; superseded by Python + JAX).

## Getting Started

Install dependencies using [`uv`](https://docs.astral.sh/uv/) with the desired JAX backend extra (`cpu`, `cu130`, or `rocm`):

```bash
uv sync --extra cpu
```

Run the test suite, inspect an experiment config, or launch a simulation via `edsim`:

```bash
uv run pytest -v
uv run edsim inspect configs/flying_mirror_chen2022.py
uv run edsim run configs/flying_mirror_chen2022.py
uv run edsim plot runs/flying_mirror_chen2022/latest --extended-oam
uv run edsim analyze runs/flying_mirror_chen2022/latest --extended-oam
```

## Documentation

- [Theoretical & Numerical Physics Formulation](docs/physics.md) — End-to-end mathematical derivation of incident LG beams, Lorentz trajectories, Liénard–Wiechert radiation, OAM diagnostics, total energy accounting, and flying-mirror benchmarks.
- [Physics & Unit Conventions](docs/conventions.md) — Atomic units, $\mathbf{B}$-field and beam normalizations, Parseval spectral energy flux, OAM sign conventions, and analytical benchmarks.
- [Codebase Architecture](docs/architecture.md) — Subpackage architecture, `configs/` + `edsim` CLI, JAX `float64`/sharding execution model, and `RunStore` serialization.
- [Agent Guidelines](AGENTS.md) — Concise repository guide for AI coding assistants (following the [AGENTS.md](https://agents.md/) specification).

## Credits

Gabriel Majeri and Mădălina Boca,
University of Bucharest

## AI usage

While the initial ideas and code was written by humans, we've since come to rely heavily on Gemini and Claude for developing and refining the code.
