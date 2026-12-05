import gzip
import json

import pytest

from wolfbench.core.validate import file_sha256, require_scientific_acceptance, run_validation


def test_validation_persists_every_run_and_cannot_release_on_engineering_alone(tmp_path):
    report = run_validation(tmp_path, seeds=(11,))
    assert report["engineering_status"] == "passed"
    assert report["run_count"] == 3 and report["failed_count"] == 0
    assert report["formal_gate"]["status"] == "blocked"
    with pytest.raises(ValueError, match="incomplete"):
        require_scientific_acceptance(report)
    for row in report["runs"]:
        path = tmp_path / row["artifact"]
        assert file_sha256(path) == row["artifact_sha256"]
        result = json.loads(gzip.decompress(path.read_bytes()))
        assert result["network"]["edges"]
        assert all(result["engineering_checks"].values())
    with pytest.raises(FileExistsError):
        run_validation(tmp_path, seeds=(11,))


def test_release_requires_every_gate_and_evidence_hash():
    for report in ({}, {"engineering_status": "passed", "scientific_gates": {}}):
        with pytest.raises(ValueError):
            require_scientific_acceptance(report)


def test_installed_package_source_manifest_does_not_assume_checkout(tmp_path, monkeypatch):
    import wolfbench.core.validate as module

    monkeypatch.setattr(
        module, "__file__", str(tmp_path / "site-packages/wolfbench/core/validate.py")
    )
    report = run_validation(tmp_path / "run", seeds=(11,))
    records = json.loads((tmp_path / "run/source_manifest.json").read_text())
    assert records and any(r["path"] == "core/validate.py" for r in records)
    assert report["source_manifest_sha256"] == file_sha256(tmp_path / "run/source_manifest.json")
