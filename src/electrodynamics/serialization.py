import json
from datetime import datetime
from json import JSONEncoder
from pathlib import Path
from typing import Any

import jax
import jax_dataclasses as jdc
import numpy as np

from electrodynamics.beams import GaussianBeamParameters
from electrodynamics.detector import (
    AnyDetectorParameters,
    DetectorParameters,
    DiskDetectorParameters,
)
from electrodynamics.pulse import GaussianPulseParameters


class ConfigurationEncoder(JSONEncoder):
    "JSON encoder for experiment configuration dictionaries."

    def default(self, obj):
        if jdc.is_dataclass(obj):
            if isinstance(obj, GaussianBeamParameters):
                d = jdc.asdict(obj)
                # Since the waist radius is usually expressed as a multiple of the wavelength,
                # include a human-readable value here as well.
                d["waist_radius_in_multiples_of_lambda"] = (
                    f"{d['waist_radius'] / d['wavelength']} * wavelength"
                )
                return d

            if isinstance(obj, GaussianPulseParameters):
                d = jdc.asdict(obj)
                d["phi_0_in_multiples_of_tau_0"] = f"{d['phi_0'] / d['tau_0']} * tau_0"
                return d

            return jdc.asdict(obj)  # pyright: ignore[reportArgumentType]

        if isinstance(obj, complex):
            return {"real": obj.real, "imag": obj.imag}

        if isinstance(obj, (jax.Array, np.ndarray)):
            return obj.tolist()

        if isinstance(obj, np.generic):
            return obj.item()

        return super().default(obj)


def prepare_output_directory(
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


def save_json(path: Path, data: dict[str, Any]) -> None:
    "Serializes `data` to JSON using `ConfigurationEncoder`."
    with open(path, "w") as file:
        json.dump(data, file, indent=2, cls=ConfigurationEncoder)


def load_json(path: Path) -> dict[str, Any]:
    "Loads and parses a JSON file from `path`."
    with open(path) as file:
        return json.load(file)


def detector_parameters_from_config(
    config: dict[str, Any], local_coords_2d: np.ndarray | None = None
) -> AnyDetectorParameters:
    """Reconstructs `DetectorParameters` or `DiskDetectorParameters` from a saved
    `configuration.json` dictionary, falling back to `local_coords_2d` shape/span
    inference for legacy runs that omitted `detector_parameters`.
    """
    det_cfg = config.get("detector_parameters")
    if isinstance(det_cfg, dict):
        if "radius" in det_cfg:
            return DiskDetectorParameters(
                radius=float(det_cfg["radius"]),
                num_radial=int(det_cfg["num_radial"]),
                num_azimuthal=int(det_cfg["num_azimuthal"]),
                radial_sampling=det_cfg.get("radial_sampling", "gauss-legendre"),
            )
        if "width" in det_cfg:
            return DetectorParameters(
                width=float(det_cfg["width"]),
                height=float(det_cfg["height"]),
                grid_size_x=int(det_cfg["grid_size_x"]),
                grid_size_y=int(det_cfg["grid_size_y"]),
            )

    if local_coords_2d is not None:
        if local_coords_2d.ndim != 3 or local_coords_2d.shape[-1] != 3:
            raise ValueError(
                f"local_coords_2d must have shape (N1, N2, 3), got {local_coords_2d.shape}"
            )
        x = local_coords_2d[:, :, 0]
        y = local_coords_2d[:, :, 1]
        r = np.hypot(x, y)
        is_polar = (config.get("detector_shape") == "disk") or bool(
            not np.allclose(x[:, :1], x) and np.allclose(r[:, :1], r)
        )
        if is_polar:
            radii = r[:, 0]
            laser_cfg = config.get("laser_parameters")
            if (
                "detector_width_lambda" in config
                and isinstance(laser_cfg, dict)
                and "wavelength" in laser_cfg
            ):
                radius = (
                    0.5
                    * float(config["detector_width_lambda"])
                    * float(laser_cfg["wavelength"])
                )
            elif len(radii) > 1:
                radius = float(radii[-1] + 0.5 * (radii[-1] - radii[-2]))
            else:
                radius = float(2.0 * radii[0])
            return DiskDetectorParameters(
                radius=radius,
                num_radial=local_coords_2d.shape[0],
                num_azimuthal=local_coords_2d.shape[1],
            )

        width = float(abs(local_coords_2d[-1, 0, 0] - local_coords_2d[0, 0, 0]))
        height = float(abs(local_coords_2d[0, -1, 1] - local_coords_2d[0, 0, 1]))
        return DetectorParameters(
            width=width,
            height=height,
            grid_size_x=local_coords_2d.shape[0],
            grid_size_y=local_coords_2d.shape[1],
        )

    raise ValueError("Cannot reconstruct detector_parameters from configuration.")


def resolve_existing_run_directory(
    experiment_name: str,
    run_dir: Path | None = None,
    overwrite: bool = False,
    overwrite_run_tag: str = "latest",
    run_tag: str = "",
    runs_root: Path = Path("runs"),
) -> Path:
    """Resolves and validates an existing simulation run directory for `--plot-only` mode."""
    if run_dir is not None:
        target = run_dir
    elif run_tag:
        target = runs_root / experiment_name / run_tag
    elif overwrite:
        target = runs_root / experiment_name / overwrite_run_tag
    else:
        raise ValueError(
            "When using --plot-only, specify --run-dir <path> (or --overwrite / --run-tag <tag>) to select an existing run directory."
        )

    if not target.is_dir() or not (target / "configuration.json").is_file():
        raise FileNotFoundError(
            f"Expected an existing simulation run directory containing configuration.json at '{target}'"
        )
    return target
