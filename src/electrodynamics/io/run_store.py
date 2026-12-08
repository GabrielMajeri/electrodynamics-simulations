from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from electrodynamics.io.serialization import load_json, save_json


def prepare_run_directory(
    experiment_name: str,
    run_datetime: datetime,
    overwrite: bool = False,
    overwrite_run_tag: str = "latest",
    run_tag: str = "",
    timestamp_suffix: str = "",
    runs_root: Path = Path("runs"),
) -> Path:
    "Creates and returns the output directory for a simulation run."
    if run_tag:
        output_directory = runs_root / experiment_name / run_tag
    elif overwrite:
        output_directory = runs_root / experiment_name / overwrite_run_tag
    else:
        timestamp = run_datetime.strftime("%Y-%m-%d_%H-%M-%S")
        tag = f"{timestamp_suffix}_{timestamp}" if timestamp_suffix else timestamp
        output_directory = runs_root / experiment_name / tag

    output_directory.mkdir(parents=True, exist_ok=True)
    return output_directory


def resolve_existing_run_directory(
    experiment_name: str,
    run_dir: Path | None = None,
    overwrite: bool = False,
    overwrite_run_tag: str = "latest",
    run_tag: str = "",
    runs_root: Path = Path("runs"),
) -> Path:
    """Resolves and validates an existing simulation or script run directory."""
    if run_dir is not None:
        target = run_dir
    elif run_tag:
        target = runs_root / experiment_name / run_tag
    elif overwrite:
        target = runs_root / experiment_name / overwrite_run_tag
    else:
        raise ValueError(
            "Specify --run-dir <path> (or --overwrite / --run-tag <tag>) to select an existing run directory."
        )

    if not target.is_dir() or (
        not (target / "config.json").is_file()
        and not (target / "configuration.json").is_file()
    ):
        raise FileNotFoundError(
            f"Expected an existing run directory containing config.json or configuration.json at '{target}'"
        )
    return target


@dataclass(frozen=True)
class RunStore:
    """Standardized on-disk layout for simulation runs:
    - ``config.json``: canonical tagged JSON of resolved ``SimulationConfig`` + kinematics
    - ``observables/<name>.npz``: compressed or uncompressed NumPy arrays per observable
    - ``summaries/<name>.json``: structured analytical summaries (regime, energy, extended_oam)
    - ``plots/``: generated figures
    """

    root: Path

    @classmethod
    def create(
        cls,
        experiment_name: str,
        run_datetime: datetime,
        *,
        overwrite: bool = False,
        overwrite_run_tag: str = "latest",
        run_tag: str = "",
        timestamp_suffix: str = "",
        runs_root: Path = Path("runs"),
    ) -> RunStore:
        root = prepare_run_directory(
            experiment_name=experiment_name,
            run_datetime=run_datetime,
            overwrite=overwrite,
            overwrite_run_tag=overwrite_run_tag,
            run_tag=run_tag,
            timestamp_suffix=timestamp_suffix,
            runs_root=runs_root,
        )
        store = cls(root=root)
        store.ensure_dirs()
        return store

    @classmethod
    def open(cls, run_dir: Path) -> RunStore:
        if not run_dir.is_dir() or not (run_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Expected a RunStore directory containing config.json at '{run_dir}'"
            )
        return cls(root=run_dir)

    @property
    def config_path(self) -> Path:
        return self.root / "config.json"

    @property
    def observables_dir(self) -> Path:
        return self.root / "observables"

    @property
    def summaries_dir(self) -> Path:
        return self.root / "summaries"

    @property
    def plots_dir(self) -> Path:
        return self.root / "plots"

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.observables_dir.mkdir(parents=True, exist_ok=True)
        self.summaries_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    def save_config(self, config_payload: dict[str, Any]) -> None:
        save_json(self.config_path, config_payload)

    def load_config(self) -> dict[str, Any]:
        return load_json(self.config_path)

    def observable_path(self, name: str) -> Path:
        return self.observables_dir / f"{name}.npz"

    def has_observable(self, name: str) -> bool:
        return self.observable_path(name).is_file()

    def list_observables(self) -> list[str]:
        if not self.observables_dir.is_dir():
            return []
        return sorted(p.stem for p in self.observables_dir.glob("*.npz"))

    def save_observable(self, name: str, **arrays: Any) -> Path:
        self.observables_dir.mkdir(parents=True, exist_ok=True)
        path = self.observable_path(name)
        np_arrays = {k: np.asarray(v) for k, v in arrays.items() if v is not None}
        np.savez(path, allow_pickle=True, **np_arrays)
        return path

    def load_observable(self, name: str) -> dict[str, np.ndarray]:
        path = self.observable_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Observable '{name}' not found at '{path}'")
        with np.load(path, allow_pickle=False) as data:
            return {k: np.asarray(data[k]) for k in data.files}

    def summary_path(self, name: str) -> Path:
        return self.summaries_dir / f"{name}.json"

    def has_summary(self, name: str) -> bool:
        return self.summary_path(name).is_file()

    def save_summary(self, name: str, data: dict[str, Any]) -> Path:
        path = self.summary_path(name)
        save_json(path, data)
        return path

    def load_summary(self, name: str) -> dict[str, Any]:
        path = self.summary_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Summary '{name}' not found at '{path}'")
        return load_json(path)
