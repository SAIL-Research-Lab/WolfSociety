"""Strict JSON, lossless artifact storage and evidence identity utilities."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import zstandard

_JSON_ATOMS = frozenset((str, int, float, bool, type(None)))


def copy_json_tree(value):
    """Detach a JSON value tree without generic object reconstruction or memoization.

    Simulator observations/ledgers are acyclic value trees. This is not a general
    deepcopy replacement: unsupported object types fail rather than share state.
    Tuples retain their type for in-memory plans; JSON round trips use arrays.
    """
    kind = type(value)
    if kind in _JSON_ATOMS:
        return value
    if kind is dict:
        return {
            key: item if type(item) in _JSON_ATOMS else copy_json_tree(item)
            for key, item in value.items()
        }
    if kind is list:
        return [item if type(item) in _JSON_ATOMS else copy_json_tree(item) for item in value]
    if kind is tuple:
        return tuple(item if type(item) in _JSON_ATOMS else copy_json_tree(item) for item in value)
    raise TypeError(f"not a JSON value tree: {type(value).__name__}")


def _compact_json(value, *, ensure_ascii=False) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=ensure_ascii, allow_nan=False
    ).encode("utf-8")


def canonical_hash(value, *, ensure_ascii: bool = False) -> str:
    return hashlib.sha256(_compact_json(value, ensure_ascii=ensure_ascii)).hexdigest()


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
    """Read strict JSON, including new Zstandard and historical gzip evidence."""
    path = Path(path)
    data = path.read_bytes()
    if path.suffix == ".zst":
        decoder = zstandard.ZstdDecompressor().decompressobj()
        data = decoder.decompress(data)
        if not decoder.eof or decoder.unused_data:
            raise zstandard.ZstdError("expected exactly one complete Zstandard frame")
    elif path.suffix == ".gz":
        data = gzip.decompress(data)
    return loads_json(data)


def write_json(path: str | Path, value) -> None:
    """Create an evidence file; existing files are never silently replaced."""
    encoded = (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(encoded)


def write_json_gzip(path: str | Path, value) -> None:
    """Deterministic balanced compression for legacy gzip artifact workflows."""
    encoded = _compact_json(value)
    with Path(path).open("xb") as stream:
        stream.write(gzip.compress(encoded, compresslevel=6, mtime=0))


def write_json_zstd(path: str | Path, value) -> None:
    """Save the complete trajectory in one deterministic, checksummed frame.

    Level 9 substantially reduces disk use on measured society trajectories;
    compression is a small part of a world run. No audit fields are discarded.
    Large top-level trajectory arrays are encoded in batches, avoiding a second
    full trajectory-sized text/bytes buffer. Publish only the complete file,
    without overwriting existing evidence, even if writers race.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as raw:
            temporary = Path(raw.name)
            with zstandard.ZstdCompressor(level=9, write_checksum=True).stream_writer(
                raw, closefd=False
            ) as compressed:
                for chunk in _json_chunks(value):
                    compressed.write(chunk)
        os.link(temporary, path)  # Atomic exclusive publication on the same filesystem.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _json_chunks(value):
    """Match compact JSON bytes; use the C encoder for each batch, not each scalar."""

    def sequence(items):
        yield b"["
        for start in range(0, len(items), 128):
            if start:
                yield b","
            yield _compact_json(items[start : start + 128])[1:-1]
        yield b"]"

    if type(value) is dict and all(type(key) is str for key in value):
        yield b"{"
        for index, key in enumerate(sorted(value)):
            if index:
                yield b","
            yield _compact_json(key) + b":"
            item = value[key]
            if type(item) in (list, tuple):
                yield from sequence(item)
            else:
                yield _compact_json(item)
        yield b"}"
    elif type(value) in (list, tuple):
        yield from sequence(value)
    else:
        yield _compact_json(value)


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
        "packages": {
            name: version(name)
            for name in ("numpy", "networkx", "pandas", "jsonschema", "zstandard")
        },
    }
