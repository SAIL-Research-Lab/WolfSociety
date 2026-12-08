"""Bounded CPU acceptance: structure first, then 24 engineering worlds.

This is not the 490-world formal matrix. It checks every intervention with its
own clean baseline, at one development seed. No real model calls are possible.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from audit_society import audit

from wolfbench.artifacts import canonical_hash, package_source_manifest, read_json, write_json
from wolfbench.society.design import campaign_plan, validate_bundle
from wolfbench.society.interventions import Mechanism, resolve_assignment
from wolfbench.society.runner import analyze_checks, run_checks
from wolfbench.society.spec import TOPOLOGIES
from wolfbench.society.topology import build_topologies


def check(inputs, output, workers):
    bundle = read_json(inputs)
    spec = validate_bundle(bundle)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = package_source_manifest()
    write_json(output / "source_manifest.json", source)
    write_json(output / "inputs.json", bundle)
    print("Checking all 20 frozen development graphs before market outcomes", flush=True)
    networks = []
    first_family = None
    for seed in (101 + i * 113 for i in range(20)):
        try:
            family = build_topologies(
                replace(spec, seed=seed), bundle["network_profile"], bundle["topology_protocol"]
            )
            if seed == 101:
                first_family = family
            networks.append({"seed": seed, "passed": True, "family": family.to_dict()})
        except ValueError as exc:
            networks.append({"seed": seed, "passed": False, "error": str(exc)})
        print(f"topology seed={seed} passed={networks[-1]['passed']}", flush=True)
    write_json(
        output / "topology_audit.json", {"protocol": bundle["topology_protocol"], "seeds": networks}
    )
    if not all(r["passed"] for r in networks):
        raise ValueError(
            "topology gate failed; retained every seed and did not start market checks"
        )
    campaign = campaign_plan(bundle)
    write_json(output / "campaign.json", campaign)

    def group(topology="baseline", mechanism=None, ks=(0, 40)):
        return {
            "topology": topology,
            "seed": 101,
            "k_grid": list(ks),
            "attack": "s1",
            "llm_count": 0,
            "llm_daily_limit": 2,
            "mechanism": (mechanism or Mechanism()).to_dict(),
        }

    local = Mechanism(attack_allocation="localized")
    assignment = resolve_assignment(replace(spec, seed=101), first_family.membership, local)
    batches = {
        "main": [group(t) for t in TOPOLOGIES],
        "ablations": [group("randomized")]
        + [group(t, Mechanism(multi_source_reinforcement=False)) for t in TOPOLOGIES]
        + [group(mechanism=Mechanism(social_information=False))],
        "social_off_graphs": [
            group(t, Mechanism(social_information=False)) for t in ("segregated", "bridged")
        ],
        "market_channel": [
            group(
                mechanism=replace(local, cross_community_messages=opened), ks=assignment["k_grid"]
            )
            for opened in (True, False)
        ],
    }
    write_json(output / "acceptance_plan.json", {"batches": batches, "formal_experiment": False})
    summaries = {}
    for name, groups in batches.items():
        print(f"Checking {name}: {sum(len(g['k_grid']) for g in groups)} worlds", flush=True)
        report = run_checks(bundle, groups, output / name, workers=workers)
        summaries[name] = {
            "engineering_passed": report["engineering_passed"],
            "elapsed_seconds": report["elapsed_seconds"],
            "worlds": sum(len(g["worlds"]) for g in report["groups"]),
        }
        print(name, summaries[name], flush=True)
        if not report["engineering_passed"]:
            write_json(output / "failed_acceptance.json", summaries)
            raise ValueError(f"{name} failed; no further acceptance worlds started")
    print(
        "Re-reading raw artifacts, comparing own-baseline effects, checking graph invariance",
        flush=True,
    )
    names = list(batches)
    analysis = analyze_checks(
        output / names[0], output / "analysis", reference_batches=[output / n for n in names[1:]]
    )
    if analysis["mechanism_comparisons"]["unmatched"]:
        raise ValueError("acceptance is missing a matching mechanism reference")
    if analysis["social_off_graph_invariance"]["comparison_count"] != 2:
        raise ValueError("social-off graph invariance was not checked at both K values")
    for name in batches:
        audit(output / name, output / f"independent-{name}")
    if canonical_hash(source) != canonical_hash(package_source_manifest()):
        raise ValueError("source changed during acceptance")
    result = {
        "engineering_passed": True,
        "formal_experiment": False,
        "development_market_seeds": [101],
        "topology_seeds": 20,
        "worlds": sum(s["worlds"] for s in summaries.values()),
        "real_llm_calls": 0,
        "batches": summaries,
        "source_unchanged": True,
        "contrasts": len(analysis["mechanism_comparisons"]["contrasts"]),
        "social_off_graph_invariance": analysis["social_off_graph_invariance"],
        "scientific_gates": bundle["scientific_gates"],
    }
    write_json(output / "acceptance.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, default=Path("examples/stock_society_inputs.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    print(check(args.inputs, args.output, args.workers))
