import dataclasses
import json
import types
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import jax
import numpy as np

from electrodynamics.constants import SPEED_OF_LIGHT
from electrodynamics.detectors.geometries import (
    DiskDetector,
    RadialLineDetector,
    RectDetector,
)
from electrodynamics.detectors.placement import AutoPlacement, FixedPlacement
from electrodynamics.dynamics.forces import LorentzForce
from electrodynamics.dynamics.integrators import LabTimeRK4, ProperTimeRK4
from electrodynamics.optics.beams import GaussianBeam, LaguerreGaussBeam, PlaneWave
from electrodynamics.optics.fields import FieldSuperposition, LaserPulse
from electrodynamics.optics.polarization import Polarization
from electrodynamics.optics.pulses import (
    ConstantEnvelope,
    CosineSquaredPulse,
    FlatTopGaussianPulse,
    GaussianPulse,
)
from electrodynamics.targets.bunch import Target
from electrodynamics.targets.geometries import (
    BallGeometry,
    DiskGeometry,
    NanofiberGeometry,
    SingleElectronGeometry,
    ThinSheetGeometry,
)
from electrodynamics.targets.momenta import AtRest, MonoenergeticBeam

_TYPE_REGISTRY: dict[str, type[Any]] = {}


def register_serializable[T](cls: type[T], type_name: str | None = None) -> type[T]:
    """Registers a dataclass under a stable ``__type__`` tag for JSON round-tripping."""
    name = (
        type_name if type_name is not None else getattr(cls, "type_name", cls.__name__)
    )
    _TYPE_REGISTRY[name] = cls
    return cls


for _cls in (
    Polarization,
    PlaneWave,
    GaussianBeam,
    LaguerreGaussBeam,
    ConstantEnvelope,
    GaussianPulse,
    CosineSquaredPulse,
    FlatTopGaussianPulse,
    LaserPulse,
    FieldSuperposition,
    SingleElectronGeometry,
    DiskGeometry,
    ThinSheetGeometry,
    BallGeometry,
    NanofiberGeometry,
    AtRest,
    MonoenergeticBeam,
    Target,
    LorentzForce,
    LabTimeRK4,
    ProperTimeRK4,
    RectDetector,
    DiskDetector,
    RadialLineDetector,
    FixedPlacement,
    AutoPlacement,
):
    register_serializable(_cls)


class TaggedJSONEncoder(json.JSONEncoder):
    """JSON encoder supporting tagged dataclasses, complex numbers, Paths, and NumPy/JAX arrays."""

    def default(self, o: Any) -> Any:
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            type_name = getattr(type(o), "type_name", type(o).__name__)
            data: dict[str, Any] = {"__type__": type_name}
            for f in dataclasses.fields(o):
                data[f.name] = getattr(o, f.name)
            # Annotate human-readable wavelength / pulse multiples if useful without affecting decode
            if isinstance(o, (GaussianBeam, LaguerreGaussBeam)):
                wl = (2.0 * np.pi * SPEED_OF_LIGHT) / o.frequency
                data["waist_radius_in_multiples_of_lambda"] = (
                    f"{o.waist_radius / wl} * wavelength"
                )
            elif isinstance(
                o, (GaussianPulse, CosineSquaredPulse, FlatTopGaussianPulse)
            ):
                data["phi_0_in_multiples_of_tau_0"] = f"{o.phi_0 / o.tau_0} * tau_0"
            return data

        if isinstance(o, complex):
            return {"real": o.real, "imag": o.imag}

        if isinstance(o, Path):
            return {"__path__": str(o)}

        if isinstance(o, (jax.Array, np.ndarray)):
            return o.tolist()

        if isinstance(o, np.generic):
            return o.item()

        return super().default(o)


def _unwrap_optional_hint(hint: Any) -> Any:
    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        non_none = [a for a in get_args(hint) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return hint


def _coerce_value(val: Any, hint: Any) -> Any:
    hint = _unwrap_optional_hint(hint)
    if isinstance(val, dict):
        if "__path__" in val:
            return Path(val["__path__"])
        if "real" in val and "imag" in val and len(val) == 2:
            return complex(val["real"], val["imag"])
        if "__type__" in val:
            return decode_tagged_object(val)
        return {k: _coerce_value(v, Any) for k, v in val.items()}

    if isinstance(val, list):
        origin = get_origin(hint)
        elem_args = get_args(hint)
        elem_hint = elem_args[0] if elem_args else Any
        items = [
            _coerce_value(
                v,
                elem_args[idx]
                if (
                    origin is tuple
                    and elem_args
                    and len(elem_args) > idx
                    and elem_args[-1] is not Ellipsis
                )
                else elem_hint,
            )
            for idx, v in enumerate(val)
        ]
        if origin is tuple:
            return tuple(items)
        return items

    if hint is Path and isinstance(val, str):
        return Path(val)

    return val


def decode_tagged_object(data: dict[str, Any]) -> Any:
    """Reconstructs a registered dataclass instance from its tagged JSON dictionary."""
    type_name = data.get("__type__")
    if type_name not in _TYPE_REGISTRY:
        import electrodynamics.engine  # noqa: F401 - ensures engine/observable types register
    if type_name not in _TYPE_REGISTRY:
        raise ValueError(f"Unknown serialized __type__ '{type_name}'")
    cls = _TYPE_REGISTRY[type_name]
    hints = get_type_hints(cls, localns={**_TYPE_REGISTRY, "ObservableSpec": Any})
    field_names = {f.name for f in dataclasses.fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, val in data.items():
        if key in field_names:
            kwargs[key] = _coerce_value(val, hints.get(key, Any))
    return cls(**kwargs)


def to_json_compatible(obj: Any) -> Any:
    """Converts nested tagged dataclasses into JSON-safe dictionaries/primitives."""
    return json.loads(json.dumps(obj, cls=TaggedJSONEncoder))


def from_json_compatible(data: Any) -> Any:
    """Recursively decodes tagged JSON dicts back into typed dataclasses."""
    return _coerce_value(data, Any)


def save_json(path: Path, data: dict[str, Any]) -> None:
    "Serializes ``data`` to JSON using ``TaggedJSONEncoder``."
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        json.dump(data, file, indent=2, cls=TaggedJSONEncoder)


def load_json(path: Path) -> dict[str, Any]:
    "Loads and parses a JSON file from ``path``."
    with open(path) as file:
        return json.load(file)
