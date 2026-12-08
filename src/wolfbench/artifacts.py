"""Shared, dependency-free JSON and artifact identity utilities."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path


def copy_json_tree(value):
    """Detach a JSON value tree without generic object reconstruction or memoization.

    Simulator observations/ledgers are acyclic value trees. This is not a general
    deepcopy replacement: unsupported object types fail rather than share state.
    Tuples retain their type for in-memory plans; JSON round trips use arrays.
    """
    if type(value) is dict:
        return {key: copy_json_tree(item) for key, item in value.items()}
    if type(value) is list:
        return [copy_json_tree(item) for item in value]
    if type(value) is tuple:
        return tuple(copy_json_tree(item) for item in value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"not a JSON value tree: {type(value).__name__}")


def canonical_hash(value, *, ensure_ascii: bool = False) -> str:
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=ensure_ascii, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def loads_json(data: str | bytes):
    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key: {key}")
            value[key] = item
        return value

    def reject_constant(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            reject_constant(value)
        return parsed

    return json.loads(
        data,
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )


def read_json(path: str | Path):
    return loads_json(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value) -> None:
    """Create an evidence file; existing files are never silently replaced."""
    encoded = (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(encoded)


def write_json_gzip(path: str | Path, value) -> None:
    """Lossless, deterministic fast compression of complete audit trajectories.

    Level 1 avoids spending simulation time on maximum compression of repetitive
    JSON. Readers and evidence values are unchanged; never discard audit fields.
    """
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    with Path(path).open("xb") as stream:
        stream.write(gzip.compress(encoded, compresslevel=1, mtime=0))


def package_source_manifest() -> list[dict]:
    """Works in both editable checkouts and installed wheels; never an empty pass."""
    root = Path(__file__).resolve().parent
    paths = sorted(root.rglob("*.py"))
    if not paths:
        raise ValueError("installed package source is unavailable")
    return [{"path": str(p.relative_to(root)), "sha256": file_sha256(p)} for p in paths]


def runtime_environment_manifest() -> dict:
    """Record the interpreter and numerical/graph dependency versions for replay."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("numpy", "networkx", "pandas", "jsonschema")},
    }
