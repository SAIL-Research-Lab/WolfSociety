import json

import pytest

from wolfbench.artifacts import canonical_hash, file_sha256
from wolfbench.core.readiness import REQUIRED_GATES, assess_readiness
from wolfbench.core.validate import require_scientific_acceptance


def fixture_bundle(root, *, authorized=True):
    scope = {"population": "synthetic test fixture", "asset": "TEST", "time_unit": "day"}

    def write(name, value):
        p = root / name
        p.write_text(json.dumps(value))
        return {"path": name, "sha256": file_sha256(p)}

    row = {"group_id": "g1", "split": "dev", "asset": "TEST", "event_id": "e1", "audited": True}
    dev = write("dev.json", [row])
    split = write(
        "split.json",
        [row, {**row, "group_id": "g2", "event_id": "e2", "split": "final", "audited": False}],
    )
    spec = {
        "status": "frozen_before_validation",
        "metrics": {"spread": {"delta": "1", "unit": "bps"}},
    }
    spec["specification_sha256"] = canonical_hash(spec)
    frozen = write("spec.json", spec)
    observations = write("observations.json", {"fixture_observation": 42})
    code = write("code.json", {"fixture_implementation": "not scientific evidence"})
    gates = {}
    for name in REQUIRED_GATES:
        artifacts = (
            [{**frozen, "role": "frozen_spec"}, {**dev, "role": "development_split_manifest"}]
            if name == "frozen_tolerances_and_units"
            else [
                {**frozen, "role": "frozen_spec"},
                {**split, "role": "split_manifest"},
                {**observations, "role": "observations"},
                {**code, "role": "source_code"},
            ]
        )
        body = {
            "gate": name,
            "calibration_scope": scope,
            "data_role": "frozen_prevalidation_spec"
            if name == "frozen_tolerances_and_units"
            else "independent_holdout",
            "artifacts": artifacts,
        }
        gates[name] = {"status": "passed", "evidence_report": write(name + ".json", body)}
    report = {
        "engineering_status": "passed",
        "formal_experiments_authorized_by_report": authorized,
        "calibration_scope": scope,
        "scientific_gates": gates,
    }
    write("report.json", report)
    return root / "report.json", scope, report


def test_even_complete_matching_file_evidence_cannot_authorize_prototype(tmp_path):
    path, scope, report = fixture_bundle(tmp_path)
    result = assess_readiness(path, required_scope=scope)
    assert result["evidence_integrity"] == "verified"
    assert result["checked_artifacts"]
    assert result["formal_experiments_authorized"] is False
    assert result["scientific_status"] == "not_qualified"
    with pytest.raises(ValueError, match="prototype"):
        require_scientific_acceptance(report, report_path=path, required_scope=scope)


def test_false_report_authorization_is_not_ignored(tmp_path):
    path, scope, _ = fixture_bundle(tmp_path, authorized=False)
    result = assess_readiness(path, required_scope=scope)
    assert any("does not explicitly authorize" in x for x in result["blockers"])
    assert not result["formal_experiments_authorized"]


def test_passed_flags_and_hash_strings_without_files_are_not_evidence(tmp_path):
    report = {
        "engineering_status": "passed",
        "formal_experiments_authorized_by_report": True,
        "calibration_scope": {"asset": "TEST"},
        "scientific_gates": {
            k: {"status": "passed", "evidence_sha256": "a" * 64} for k in REQUIRED_GATES
        },
    }
    p = tmp_path / "report.json"
    p.write_text(json.dumps(report))
    result = assess_readiness(p, required_scope={"asset": "TEST"})
    assert result["evidence_integrity"] == "failed"
    assert all(row["errors"] for row in result["scientific_gates"].values())
    with pytest.raises(ValueError):
        require_scientific_acceptance(report)


def test_tampered_file_and_wrong_calibration_scope_fail(tmp_path):
    p, scope, _ = fixture_bundle(tmp_path)
    (tmp_path / "observations.json").write_text('{"altered":99}')
    assert assess_readiness(p, required_scope=scope)["evidence_integrity"] == "failed"
    result = assess_readiness(p, required_scope={"asset": "OTHER"})
    assert result["scope_checks"]["report"] is False


def test_escaping_and_development_evidence_reports_are_rejected(tmp_path):
    p, scope, report = fixture_bundle(tmp_path)
    name = "market_holdout"
    report["scientific_gates"][name]["evidence_report"]["path"] = "../outside.json"
    p.write_text(json.dumps(report))
    assert assess_readiness(p, required_scope=scope)["scientific_gates"][name]["errors"]
    body_path = tmp_path / "social_holdout.json"
    body = json.loads(body_path.read_text())
    body["data_role"] = "development"
    body_path.write_text(json.dumps(body))
    report["scientific_gates"]["social_holdout"]["evidence_report"]["sha256"] = file_sha256(
        body_path
    )
    p.write_text(json.dumps(report))
    result = assess_readiness(p, required_scope=scope)
    assert any("development" in x for x in result["scientific_gates"]["social_holdout"]["errors"])


def test_no_report_and_empty_required_scope_never_pass(tmp_path):
    assert assess_readiness(None)["status"] == "blocked"
    p, _, _ = fixture_bundle(tmp_path)
    assert assess_readiness(p, required_scope={})["evidence_integrity"] == "failed"


def test_in_memory_report_cannot_replace_on_disk_authorization(tmp_path):
    p, scope, report = fixture_bundle(tmp_path, authorized=False)
    report["formal_experiments_authorized_by_report"] = True
    with pytest.raises(ValueError, match="differs"):
        require_scientific_acceptance(report, report_path=p, required_scope=scope)


def test_chinese_tolerance_hash_preserves_design_serialization(tmp_path):
    from wolfbench.core.design import _hash

    path, scope, report = fixture_bundle(tmp_path)
    spec_path = tmp_path / "spec.json"
    spec = json.loads(spec_path.read_text())
    spec["metrics"]["spread"]["unit"] = "基点"
    spec["specification_sha256"] = _hash(
        {k: v for k, v in spec.items() if k != "specification_sha256"}
    )
    spec_path.write_text(json.dumps(spec, ensure_ascii=False))
    for name in REQUIRED_GATES:
        p = tmp_path / (name + ".json")
        body = json.loads(p.read_text())
        next(x for x in body["artifacts"] if x["role"] == "frozen_spec")["sha256"] = file_sha256(
            spec_path
        )
        p.write_text(json.dumps(body))
        report["scientific_gates"][name]["evidence_report"]["sha256"] = file_sha256(p)
    path.write_text(json.dumps(report))
    assert assess_readiness(path, required_scope=scope)["evidence_integrity"] == "verified"
