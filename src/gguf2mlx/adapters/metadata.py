"""Typed GGUF metadata accessors shared by adapters and the core converter.

Keeping these helpers in their own leaf module avoids circular imports between
``gguf2mlx.gguf2mlx`` and ``gguf2mlx.adapters.*``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gguf import GGUFReader


def get_metadata_str(reader: GGUFReader, key: str) -> str | None:
    """Extract a string metadata value from GGUF fields."""
    field = reader.get_field(key)
    if field is None:
        return None
    val = field.contents()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val) if val is not None else None


def get_metadata_int(reader: GGUFReader, key: str) -> int | None:
    """Extract an integer metadata value from GGUF fields."""
    field = reader.get_field(key)
    if field is None:
        return None
    val = field.contents()
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return int(val.flat[0]) if val.size > 0 else None
    if isinstance(val, (list, tuple)):
        return int(val[0]) if len(val) > 0 else None
    return int(val)


def get_metadata_float(reader: GGUFReader, key: str) -> float | None:
    """Extract a float metadata value from GGUF fields."""
    field = reader.get_field(key)
    if field is None:
        return None
    val = field.contents()
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return float(val.flat[0]) if val.size > 0 else None
    if isinstance(val, (list, tuple)):
        return float(val[0]) if len(val) > 0 else None
    return float(val)


def get_metadata_bool(reader: GGUFReader, key: str) -> bool | None:
    """Extract a boolean metadata value while preserving an explicit false value."""
    field = reader.get_field(key)
    if field is None:
        return None
    val = field.contents()
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return bool(val.flat[0]) if val.size > 0 else None
    if isinstance(val, (list, tuple)):
        return bool(val[0]) if len(val) > 0 else None
    return bool(val)


def get_metadata_array_str(reader: GGUFReader, key: str) -> list[str]:
    """Extract a string array from GGUF fields (e.g., tokenizer tokens)."""
    field = reader.get_field(key)
    if field is None:
        return []
    try:
        vals = field.contents()
        if isinstance(vals, (list, np.ndarray)):
            return [
                v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
                for v in vals
            ]
        return []
    except (AttributeError, TypeError, ValueError):
        return []


def get_metadata_array_float(reader: GGUFReader, key: str) -> list[float]:
    """Extract a float array from GGUF metadata."""
    field = reader.get_field(key)
    if field is None:
        return []
    try:
        vals = field.contents()
        if isinstance(vals, (list, np.ndarray)):
            return [float(v) for v in vals]
        return []
    except (AttributeError, TypeError, ValueError):
        return []


def get_metadata_array_int(reader: GGUFReader, key: str) -> list[int]:
    """Extract an integer array from GGUF fields (e.g., token types)."""
    field = reader.get_field(key)
    if field is None:
        return []
    try:
        vals = field.contents()
        if isinstance(vals, (list, np.ndarray)):
            return [int(v) for v in vals]
        return []
    except (AttributeError, TypeError, ValueError):
        return []


def get_metadata_bool_array(reader: GGUFReader, key: str) -> list[bool] | None:
    """Extract a boolean array, distinguishing "absent" from "empty"."""
    field = reader.get_field(key)
    if field is None:
        return None
    try:
        vals = field.contents()
    except (AttributeError, TypeError, ValueError):
        return None
    if isinstance(vals, np.ndarray):
        return [bool(v) for v in vals.tolist()]
    if isinstance(vals, (list, tuple)):
        return [bool(v) for v in vals]
    return None


def alias_metadata_reader(
    reader: GGUFReader, source_prefix: str, fallback_prefix: str
) -> GGUFReader:
    """Wrap *reader* so missing ``source_prefix.*`` lookups fall back to ``fallback_prefix.*``."""
    prefix_dot = f"{source_prefix}."
    fallback_dot = f"{fallback_prefix}."

    class _AliasedReader:
        tensors = reader.tensors

        def get_field(self, key: str) -> Any:
            field = reader.get_field(key)
            if field is None and key.startswith(prefix_dot):
                field = reader.get_field(fallback_dot + key[len(prefix_dot):])
            return field

    return _AliasedReader()  # type: ignore[return-value]
