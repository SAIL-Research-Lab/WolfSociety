"""Offline evidence inspection, never a licence to run this prototype formally.

A readiness report contains ``calibration_scope`` and five ``scientific_gates``.
Each gate references an ``evidence_report`` with relative ``path`` and ``sha256``.
That JSON evidence report must bind the gate, the same calibration scope, a
data_role, and nonempty ``artifacts`` (path/sha256/role descriptors). Scope is
compared to the caller's independently supplied required_scope, not inferred
from a caller-controlled 'passed' flag. Hashes prove bytes, not scientific truth.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from wolfbench.artifacts import canonical_hash, file_sha256, read_json

from .design import _hash as tolerance_spec_hash
from .design import validate_split_manifest

REQUIRED_GATES = frozenset(
    {
        "market_holdout",
        "social_holdout",
        "human_behaviour_holdout",
        "joint_event_validation",
        "frozen_tolerances_and_units",
    }
)
PROTOTYPE_BLOCKER = (
    "installed runtime is an uncalibrated engineering prototype; formal execution is unsupported"
)


def contained_artifact(root: Path, relative: str) -> Path:
    """Reject aliases, traversal and symlink escapes before opening evidence."""
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or relative != relative.strip()
        or ":" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
        or PurePosixPath(relative).is_absolute()
    ):
        raise ValueError("artifact path must be a canonical relative path")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("artifact is missing or outside evidence root")
    return path


def _descriptor(root: Path, value: object, checked: list[dict]) -> Path:
    if not isinstance(value, Mapping):
        raise ValueError("artifact descriptor must be an object")
    digest = value.get("sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("artifact SHA256 must contain 64 lowercase hexadecimal characters")
    path = contained_artifact(root, value.get("path"))
    if path.stat().st_size == 0 or file_sha256(path) != digest:
        raise ValueError("artifact is empty or SHA256 does not match actual bytes")
    checked.append(
        {"path": value["path"], "sha256": digest, "bytes": path.stat().st_size, "ok": True}
    )
    return path


def _scope_matches(actual: object, required: Mapping) -> bool:
    if not isinstance(actual, Mapping) or not actual:
        return False
    # Canonicalization also rejects nonfinite values and unsupported objects.
    canonical_hash(actual)
    return all(
        key in actual and canonical_hash(actual[key]) == canonical_hash(value)
        for key, value in required.items()
    )


def assess_readiness(
    report_path: Path | None,
    *,
    evidence_root: Path | None = None,
    required_scope: Mapping | None = None,
) -> dict:
    """Read local evidence and return blockers, without writing or running models.

    Neither report booleans nor evidence hashes grant qualification. In this release
    formal_experiments_authorized is always False, even if every integrity/scope
    check succeeds. These checks cannot establish truthful labels, unseen holdouts,
    causal identification, or external scientific review from self-authored metadata.
    """
    result = {
        "schema_version": "wolfbench_readiness_v1",
        "status": "blocked",
        "scientific_status": "not_qualified",
        "formal_experiments_authorized": False,
        "runtime_supports_formal": False,
        "evidence_integrity": "not_checked",
        "scope_checks": {},
        "scientific_gates": {
            name: {"status": "missing", "errors": ["local gate evidence has not been verified"]}
            for name in sorted(REQUIRED_GATES)
        },
        "checked_artifacts": [],
        "blockers": [PROTOTYPE_BLOCKER],
        "limits": [
            "integrity and declared scope are checked, not scientific truth or independent review",
            "inspection consumes these reports as development/audit evidence, never a new untouched holdout",
        ],
    }
    if report_path is None:
        result["blockers"].append("no local readiness report supplied")
        return result
    report_path = Path(report_path).resolve()
    root = Path(evidence_root).resolve() if evidence_root is not None else report_path.parent
    try:
        if (
            not report_path.is_relative_to(root)
            or not report_path.is_file()
            or report_path.stat().st_size == 0
        ):
            raise ValueError("readiness report is missing, empty or outside evidence root")
        report = read_json(report_path)
        if not isinstance(report, Mapping):
            raise ValueError("readiness report must be an object")
        result["report_sha256"] = file_sha256(report_path)
        if report.get("formal_experiments_authorized_by_report") is not True:
            result["blockers"].append("report does not explicitly authorize formal experiments")
        if report.get("engineering_status") != "passed":
            result["blockers"].append("engineering status is not passed")
        if not isinstance(required_scope, Mapping) or not required_scope:
            raise ValueError("independent nonempty required_scope must be supplied")
        if any(
            not isinstance(k, str) or not k.strip() or v is None or v in ("", [], {})
            for k, v in required_scope.items()
        ):
            raise ValueError("required_scope must contain explicit nonempty values")
        canonical_hash(required_scope)
        result["scope_checks"]["report"] = _scope_matches(
            report.get("calibration_scope"), required_scope
        )
        if not result["scope_checks"]["report"]:
            raise ValueError("report calibration scope does not match the requested study")
        gates = report.get("scientific_gates")
        if not isinstance(gates, Mapping):
            raise ValueError("scientific_gates must be an object")
        evidence_reports = set()
        for name in sorted(REQUIRED_GATES):
            row = {"status": "not_verified", "errors": []}
            result["scientific_gates"][name] = row
            try:
                gate = gates.get(name)
                if not isinstance(gate, Mapping) or gate.get("status") != "passed":
                    raise ValueError("missing gate or gate is not reported passed")
                path = _descriptor(root, gate.get("evidence_report"), result["checked_artifacts"])
                if path in evidence_reports:
                    raise ValueError("each gate must have a distinct evidence report")
                evidence_reports.add(path)
                body = read_json(path)
                if not isinstance(body, Mapping) or body.get("gate") != name:
                    raise ValueError("evidence report is not bound to this gate")
                matched = _scope_matches(body.get("calibration_scope"), required_scope)
                result["scope_checks"][name] = matched
                if not matched:
                    raise ValueError("evidence report calibration scope mismatch")
                role = (
                    "frozen_prevalidation_spec"
                    if name == "frozen_tolerances_and_units"
                    else "independent_holdout"
                )
                if body.get("data_role") != role:
                    raise ValueError(
                        "development/audit data cannot satisfy independent holdout or frozen-spec evidence"
                    )
                artifacts = body.get("artifacts")
                if not isinstance(artifacts, list) or not artifacts:
                    raise ValueError("nonempty linked evidence artifacts required")
                required_roles = (
                    {"frozen_spec", "development_split_manifest"}
                    if name == "frozen_tolerances_and_units"
                    else {"observations", "split_manifest", "frozen_spec", "source_code"}
                )
                roles, paths, digests = set(), set(), set()
                for item in artifacts:
                    p = _descriptor(root, item, result["checked_artifacts"])
                    if p == path or p == report_path or p in paths or item["sha256"] in digests:
                        raise ValueError("duplicate, aliased or circular evidence artifacts")
                    paths.add(p)
                    digests.add(item["sha256"])
                    artifact_role = item.get("role")
                    if not isinstance(artifact_role, str) or not artifact_role:
                        raise ValueError("artifact role must be explicit")
                    roles.add(artifact_role)
                    if artifact_role in {"split_manifest", "development_split_manifest"}:
                        splits = validate_split_manifest(read_json(p))
                        if artifact_role == "development_split_manifest" and any(
                            x["split"] != "dev" for x in splits
                        ):
                            raise ValueError(
                                "tolerance development manifest includes non-development data"
                            )
                        if artifact_role == "split_manifest" and not any(
                            x["split"] == "final" for x in splits
                        ):
                            raise ValueError("holdout split manifest has no final groups")
                    if artifact_role == "frozen_spec":
                        spec = read_json(p)
                        if (
                            not isinstance(spec, Mapping)
                            or spec.get("status") != "frozen_before_validation"
                            or not isinstance(spec.get("metrics"), Mapping)
                            or not spec["metrics"]
                        ):
                            raise ValueError(
                                "candidate/unfrozen tolerances are not frozen validation specifications"
                            )
                        # Preserve design.freeze_tolerance_spec's historical
                        # ensure_ascii=True bytes, including Chinese units/rationale.
                        expected = tolerance_spec_hash(
                            {k: v for k, v in spec.items() if k != "specification_sha256"}
                        )
                        if spec.get("specification_sha256") != expected:
                            raise ValueError("frozen specification content hash mismatch")
                if not required_roles <= roles:
                    raise ValueError(
                        "linked artifacts do not cover required calibration evidence roles"
                    )
                row["status"] = "integrity_and_declared_scope_verified_not_qualified"
            except (ValueError, TypeError, OSError, KeyError) as exc:
                row["errors"].append(str(exc))
                result["blockers"].append(f"{name}: {exc}")
        result["evidence_integrity"] = (
            "verified"
            if len(result["scientific_gates"]) == len(REQUIRED_GATES)
            and all(not v["errors"] for v in result["scientific_gates"].values())
            else "failed"
        )
    except (ValueError, TypeError, OSError, KeyError) as exc:
        result["evidence_integrity"] = "failed"
        result["blockers"].append(str(exc))
    return result
