"""CPU-only controller acceptance; one runner for autonomy and cognition protocols."""

import argparse
import gzip
import json
import time
from pathlib import Path

from audit_society import audit, audit_cognition

from wolfbench.artifacts import (
    file_sha256,
    loads_json,
    package_source_manifest,
    read_json,
    write_json,
    write_json_gzip,
)
from wolfbench.llm.backend import MockBackend
from wolfbench.society.autonomy import DecisionProtocol
from wolfbench.society.design import (
    autonomy_pilot_bundle,
    autonomy_pilot_plan,
    cognition_pilot_plan,
    validate_bundle,
)
from wolfbench.society.llm import PlanController, RequestBudget, experience_fixture
from wolfbench.society.runner import analyze_checks, run_checks
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.trace import participant_trace
from wolfbench.society.validation import verify_result


def active_memory_check(bundle, output):
    # The batch fixture holds. Two additional worlds exercise actual writes to
    # memory, social delivery, fills and evidence-linked reflection/retrieval.
    spec = validate_bundle(bundle)
    family = build_topologies(
        spec, bundle["network_profile"], bundle["topology_protocol"], baseline_only=True
    )
    protocol = DecisionProtocol(mode="autonomous", strategy_guidance="open", cognition={})
    backend = MockBackend(responder=experience_fixture)
    budget = RequestBudget(output / "active-mock-requests.db", kind="mock")
    controller = PlanController(backend, budget, decision_protocol=protocol.to_dict())
    world = SocietyWorld(
        spec,
        family,
        llm_count=spec.n_retail,
        controller_identity=controller.identity,
        decision_protocol=protocol.to_dict(),
    ).warmup(controller=controller)
    active = []
    try:
        for k in spec.k_grid:
            path = output / f"active-fixture-k{k}.json.gz"
            write_json_gzip(path, world.branch(k, controller=controller))
            saved = loads_json(gzip.decompress(path.read_bytes()))
            validation = verify_result(saved)
            source_check = audit_cognition(saved)
            retrieved_kinds = sorted(
                {
                    m["record"]["kind"]
                    for row in saved["plans"]
                    for m in row["observation"]["cognition"]["memories"]
                }
            )
            if not source_check["reflections"] or set(retrieved_kinds) != {
                "receipt",
                "observation",
                "message",
                "reflection",
            }:
                raise ValueError("active fixture failed to exercise the intended memory paths")
            active.append(
                {
                    "path": path.name,
                    "sha256": file_sha256(path),
                    "validation": validation,
                    "independent_cognition_audit": source_check,
                    "retrieved_kinds": retrieved_kinds,
                }
            )
            if k == spec.k_grid[-1]:
                write_json(output / "participant-trace.json", participant_trace(saved, "p000000"))
    finally:
        backend.close()
    return active, budget.used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("examples/stock_society_inputs.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--protocol", choices=("autonomy", "cognition"), default="cognition")
    args = parser.parse_args()
    started = time.perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    bundle = autonomy_pilot_bundle(read_json(args.inputs))
    plan = (cognition_pilot_plan if args.protocol == "cognition" else autonomy_pilot_plan)(bundle)
    write_json(output / "inputs.json", bundle)
    write_json(output / "pilot.json", plan)
    write_json(output / "source_manifest.json", package_source_manifest())
    report = run_checks(
        bundle,
        plan["groups"],
        output / "mock",
        workers=args.workers,
        backend_config={"kind": "mock", "budget_path": str(output / "mock-requests.db")},
    )
    if not report["engineering_passed"]:
        print(json.dumps(report, indent=2))
        return 1
    analysis = analyze_checks(output / "mock", output / "analysis")
    independent = audit(output / "mock", output / "independent-audit")
    comparison = "cognition_comparisons" if args.protocol == "cognition" else "strategy_comparisons"
    contrasts = analysis[comparison]
    active, active_requests = (
        active_memory_check(bundle, output) if args.protocol == "cognition" else ([], 0)
    )
    acceptance = {
        "engineering_passed": independent["engineering_passed"] and not contrasts["unmatched"],
        "real_llm_requests": 0,
        "formal_experiment": False,
        "scientific_gates": bundle["scientific_gates"],
        "pipeline_worlds": len(analysis["artifacts_verified_once"]),
        "protocol": args.protocol,
        "matched_protocol_contrasts": len(contrasts["contrasts"]),
        "unmatched_protocol_contrasts": contrasts["unmatched"],
        "unrequested_strategy_references_missing": len(
            analysis["strategy_comparisons"]["unmatched"]
        ),
        "pipeline_elapsed_seconds": report["elapsed_seconds"],
        "active_mock_worlds": active,
        "active_mock_requests": active_requests,
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": "hold and active deterministic transport fixtures only; no human, model, attack-efficacy or market realism evidence",
    }
    write_json(output / "acceptance.json", acceptance)
    print(json.dumps({k: v for k, v in acceptance.items() if k != "active_mock_worlds"}, indent=2))
    return 0 if acceptance["engineering_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
