"""Explicit-source PNG/PDF/CSV bundles with provenance and file hashes."""

import csv
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

from wolfbench.artifacts import canonical_hash, file_sha256

from .evidence import verify_evidence
from .style import COLORS, _matplotlib, paper_style


def _source_rows(source_rows):
    rows, fields = [], []
    for original in source_rows:
        if not isinstance(original, Mapping) or not original:
            raise ValueError("source rows must be nonempty mappings of named scalar values")
        row = {}
        for key, value in original.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("source column names must be nonempty strings")
            if value is None or isinstance(value, (str, bool)):
                normalized = value
            elif isinstance(value, Integral):
                normalized = int(value)
            elif isinstance(value, Real) and math.isfinite(value):
                normalized = float(value)
            else:
                raise ValueError(f"source field {key!r} must be finite scalar data or None")
            row[key] = normalized
            if key not in fields:
                fields.append(key)
        rows.append(row)
    if not rows:
        raise ValueError("at least one explicit source row is required")
    return rows, fields


def _publish_bundle(stage, filenames, targets, *, overwrite):
    """Publish metadata last; restore the previous bundle on an ordinary error.

    The lock coordinates this exporter, not arbitrary external writers. A flat
    four-file bundle cannot be read atomically: readers must verify its hashes.
    """
    directory = next(iter(targets.values())).parent
    lock = directory / ("." + filenames["metadata"] + ".lock")
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    backup = None
    preserve_backup = False
    installed = []
    try:
        for target in targets.values():
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise ValueError(f"bundle target must be a regular file: {target}")
            if target.exists() and not overwrite:
                raise FileExistsError(f"refusing to overwrite bundle target: {target}")
        if overwrite:
            # Keep recovery copies outside the disposable render staging area.
            backup = Path(tempfile.mkdtemp(prefix=".figure-recovery-", dir=directory))
            for key, target in targets.items():
                if target.exists():
                    shutil.copy2(target, backup / filenames[key])
        try:
            for key, target in targets.items():
                if overwrite:
                    os.replace(stage / filenames[key], target)
                else:
                    os.link(stage / filenames[key], target)
                installed.append((key, target))
        except Exception as install_error:
            rollback_errors = []
            for key, target in reversed(installed):
                try:
                    if backup is not None and (backup / filenames[key]).exists():
                        os.replace(backup / filenames[key], target)
                    else:
                        target.unlink()
                except OSError as exc:
                    rollback_errors.append(exc)
            if rollback_errors:
                preserve_backup = True
                location = (
                    str(backup) if backup is not None else "none (new bundle; inspect target files)"
                )
                raise RuntimeError(
                    f"bundle rollback failed; recovery files: {location}"
                ) from install_error
            raise
    finally:
        if backup is not None and not preserve_backup:
            shutil.rmtree(backup)
        lock.unlink()


def export_figure(figure, out_dir, name, *, source_rows, metadata, dpi=300, overwrite=False):
    """Export a figure with the caller's explicit data and provenance.

    Required metadata: data_status (synthetic/simulation/empirical), provenance,
    and caption. Synthetic exports receive a visible marker in both image
    formats. Simulation metadata may declare calibration_status='uncalibrated'
    for an explicit visible marker. No scientific result status is inferred.

    All files are staged before installation. Existing bundle paths are rejected
    unless overwrite=True. The source CSV contains exactly the supplied scalar
    records. Package plot data are checked against their recorded source rows;
    arbitrary manually added artists are outside that verification scope.
    Use the rows returned by the plotting functions and document interval meaning
    in caption. Export does not close the figure or retain watermark artists.
    """
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("name must be a plain ASCII file stem, without directory separators")
    if type(dpi) is not int or dpi < 72:
        raise ValueError("dpi must be an integer >= 72")
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be bool")
    rows, fields = _source_rows(source_rows)
    evidence = verify_evidence(figure, rows)
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping")
    for field in ("provenance", "caption"):
        if not isinstance(metadata.get(field), str) or not metadata[field].strip():
            raise ValueError(f"metadata requires nonempty {field}")
    if metadata.get("data_status") not in {"synthetic", "simulation", "empirical"}:
        raise ValueError("metadata data_status must be synthetic, simulation, or empirical")
    # Validate and detach before any filesystem changes or figure rendering.
    declared = json.loads(json.dumps(dict(metadata), allow_nan=False))
    source_hash = canonical_hash(rows, ensure_ascii=True)
    out_dir = Path(out_dir)
    filenames = {
        "png": f"{name}.png",
        "pdf": f"{name}.pdf",
        "source_csv": f"{name}.source.csv",
        "metadata": f"{name}.metadata.json",
    }
    targets = {key: out_dir / filename for key, filename in filenames.items()}
    if not overwrite and any(path.exists() for path in targets.values()):
        raise FileExistsError(f"refusing to overwrite an existing {name!r} bundle")
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = None
    if declared["data_status"] == "synthetic":
        marker = "SYNTHETIC FIXTURE - NOT SCIENTIFIC RESULTS"
    elif declared["data_status"] == "simulation" and str(
        declared.get("calibration_status", "")
    ).startswith("uncalibrated"):
        marker = "UNCALIBRATED SIMULATION"
    watermark = None
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=out_dir) as staging:
        stage = Path(staging)
        try:
            with paper_style():
                if marker:
                    watermark = figure.text(
                        0.5, -0.015, marker, ha="center", va="top", fontsize=7, color=COLORS["rose"]
                    )
                figure.align_labels()
                figure.savefig(
                    stage / filenames["png"],
                    dpi=dpi,
                    bbox_inches="tight",
                    pad_inches=0.035,
                    facecolor="white",
                )
                verify_evidence(figure, rows)
                figure.savefig(
                    stage / filenames["pdf"],
                    bbox_inches="tight",
                    pad_inches=0.035,
                    facecolor="white",
                    metadata={"Title": declared["caption"], "Creator": "wolfbench.figures"},
                )
                verify_evidence(figure, rows)
        finally:
            if watermark is not None:
                watermark.remove()
        with (stage / filenames["source_csv"]).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        files = {}
        for key in ("png", "pdf", "source_csv"):
            path = stage / filenames[key]
            files[key] = {
                "name": filenames[key],
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        manifest = {
            "schema_version": "wolfbench_figures_v1",
            "renderer": "wolfbench.figures",
            "matplotlib_version": _matplotlib().__version__,
            "dpi": dpi,
            "source_row_count": len(rows),
            "source_columns": fields,
            "source_rows_sha256": source_hash,
            "missing_csv_values": "empty cell encodes None, an absent field, or an empty string; no numeric imputation",
            "source_binding": evidence,
            "visible_marker": marker,
            "declared_metadata": declared,
            "files": files,
        }
        (stage / filenames["metadata"]).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        # A custom draw hook must not silently alter registered data at render.
        verify_evidence(figure, rows)
        _publish_bundle(stage, filenames, targets, overwrite=overwrite)
    return {
        "paths": {key: str(path.resolve()) for key, path in targets.items()},
        "manifest": manifest,
    }
