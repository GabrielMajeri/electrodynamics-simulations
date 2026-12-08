import ast
import dataclasses
import importlib.util
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from electrodynamics.engine.config import SimulationConfig
from electrodynamics.targets.bunch import Target

_SEGMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[(\d+)\])?$")

_CONFIG_FIELD_ALIASES: dict[str, str] = {
    "laser": "fields",
    "time_grid": "time",
}


def load_config_module(path: Path) -> SimulationConfig:
    """Loads a Python simulation config file and returns ``build_config()``."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: '{path}'")

    module_name = f"_edsim_user_config_{abs(hash(resolved))}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python module specification from '{path}'")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    builder = getattr(module, "build_config", None)
    if not callable(builder):
        raise TypeError(
            f"Config module '{path}' must define a callable build_config() -> SimulationConfig"
        )

    config = builder()
    if not isinstance(config, SimulationConfig):
        raise TypeError(
            f"'{path}': build_config() must return SimulationConfig, got {type(config).__name__}"
        )
    return config


def _parse_override_expr(expr: str) -> tuple[list[tuple[str, int | None]], str]:
    if "=" not in expr:
        raise ValueError(
            f"Invalid --set override '{expr}'. Expected format '<path>=<value>'."
        )

    raw_path, raw_value = expr.split("=", 1)
    parts = [p.strip() for p in raw_path.strip().split(".") if p.strip()]
    if not parts:
        raise ValueError(f"Empty field path in override '{expr}'.")

    tokens: list[tuple[str, int | None]] = []
    for part in parts:
        match = _SEGMENT_RE.match(part)
        if match is None:
            raise ValueError(
                f"Invalid path segment '{part}' in override '{expr}'. Expected '<field>' or '<field>[<index>]'."
            )
        field_name = match.group(1)
        idx_str = match.group(2)
        tokens.append((field_name, int(idx_str) if idx_str is not None else None))
    return tokens, raw_value.strip()


def _coerce_value(raw_value: str, current_value: Any) -> Any:
    lower = raw_value.lower()
    if lower in ("none", "null"):
        return None

    if isinstance(current_value, bool):
        if lower in ("true", "1", "yes"):
            return True
        if lower in ("false", "0", "no"):
            return False
        raise ValueError(f"Expected boolean override value, got '{raw_value}'")

    if isinstance(current_value, int):
        return int(raw_value)

    if isinstance(current_value, float):
        return float(raw_value)

    if isinstance(current_value, Path):
        return Path(raw_value)

    if isinstance(current_value, tuple):
        if raw_value.startswith(("(", "[")):
            evaluated = ast.literal_eval(raw_value)
            if not isinstance(evaluated, (tuple, list)):
                raise ValueError(f"Expected tuple/list override, got '{raw_value}'")
            return tuple(evaluated)

        if not raw_value:
            return ()

        items = [s.strip() for s in raw_value.split(",")]

        if current_value and isinstance(current_value[0], float):
            return tuple(float(item) for item in items)

        if current_value and isinstance(current_value[0], int):
            return tuple(int(item) for item in items)

        return tuple(items)

    if isinstance(current_value, str):
        return raw_value

    if lower == "true":
        return True
    if lower == "false":
        return False

    try:
        return ast.literal_eval(raw_value)
    except ValueError, SyntaxError:
        return raw_value


def _resolve_field_name(obj: Any, field_name: str) -> tuple[str, list[str]]:
    """Resolves a dataclass field name, supporting convenience aliases on ``SimulationConfig`` and ``Target``."""
    field_names = [f.name for f in dataclasses.fields(obj)]
    if field_name in field_names:
        return field_name, []

    if isinstance(obj, SimulationConfig) and field_name in _CONFIG_FIELD_ALIASES:
        return _CONFIG_FIELD_ALIASES[field_name], []

    if isinstance(obj, Target):
        matches: list[str] = []
        for child_name in ("geometry", "momentum"):
            child = getattr(obj, child_name)
            if dataclasses.is_dataclass(child):
                child_fields = {f.name for f in dataclasses.fields(child)}
                if field_name in child_fields:
                    matches.append(child_name)

        if len(matches) == 1:
            return field_name, [matches[0]]

    raise KeyError(
        f"Object of type {type(obj).__name__} has no field '{field_name}'. "
        f"Available fields: {', '.join(field_names)}"
    )


def _replace_nested(
    obj: Any, tokens: list[tuple[str, int | None]], raw_value: str
) -> Any:
    if not tokens:
        return _coerce_value(raw_value, obj)

    if not dataclasses.is_dataclass(obj):
        raise TypeError(
            f"Cannot traverse into '{tokens[0][0]}' on non-dataclass object of type {type(obj).__name__}"
        )

    raw_field, index = tokens[0]
    resolved_field, redirect_prefix = _resolve_field_name(obj, raw_field)
    if redirect_prefix:
        expanded = [(child, None) for child in redirect_prefix] + list(tokens)
        return _replace_nested(obj, expanded, raw_value)

    current_attr = getattr(obj, resolved_field)
    if index is not None:
        if not isinstance(current_attr, (tuple, list)):
            raise TypeError(
                f"Field '{resolved_field}' on {type(obj).__name__} is {type(current_attr).__name__}, not subscriptable"
            )
        if index < 0 or index >= len(current_attr):
            raise IndexError(
                f"Index {index} out of bounds for '{resolved_field}' (length {len(current_attr)})"
            )
        updated_elem = _replace_nested(current_attr[index], tokens[1:], raw_value)
        new_seq = list(current_attr)
        new_seq[index] = updated_elem
        new_attr: Any = tuple(new_seq) if isinstance(current_attr, tuple) else new_seq
    else:
        new_attr = _replace_nested(current_attr, tokens[1:], raw_value)

    return dataclasses.replace(obj, **{resolved_field: new_attr})  # pyright: ignore[reportArgumentType]


def apply_overrides(
    config: SimulationConfig, overrides: Sequence[str]
) -> SimulationConfig:
    """Applies ``<path>=<value>`` overrides immutably to a ``SimulationConfig``."""
    updated = config

    for expr in overrides:
        tokens, raw_value = _parse_override_expr(expr)
        updated = _replace_nested(updated, tokens, raw_value)

    return updated
