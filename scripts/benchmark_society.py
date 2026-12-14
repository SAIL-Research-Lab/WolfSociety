"""CPU benchmark with complete trajectories and normalized scientific digests.

Only the transport is mocked. Simulation, in-run audit and artifact writes are
timed; post-run digest calculation is excluded. This cannot benchmark a GPU.
"""

import argparse
import json
import time
from pathlib import Path

from wolfbench.artifacts import (
    canonical_hash,
    package_source_manifest,
    read_json,
    runtime_environment_manifest,
    write_json,
)
from wolfbench.society.matrix import campaign_plan
from wolfbench.society.runner import run_campaign


def scientific_digests(world):
    # Source changes alter run/plan identities. IDs are not agent inputs; every
    # other value, including complete memory contents/scores, remains compared.
    ids = {p["plan_id"]: f"{p['owner']}:{p['tick']}" for p in world["plans"]}

    def normalize(value):
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(v) for v in value]
        return ids.get(value, value) if isinstance(value, str) else value

    return {
        name: canonical_hash(normalize(world[name]))
        for name in (
            "market_events",
            "social_events",
            "daily",
            "probes",
            "plans",
            "decisions",
            "trust_events",
            "belief_observations",
            "background_quote_records",
            "final_snapshot",
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("examples/stock_society_inputs.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reference", type=Path, help="benchmark.json from the same workload")
    args = parser.parse_args()
    # Three development seeds × two message routes, each with K=0 and K=1.
    bundle = read_json(args.inputs)
    plan = campaign_plan(bundle)
    started = time.perf_counter()
    report = run_campaign(
        bundle,
        plan,
        args.output,
        stage="development",
        retail=20,
        llm_count=20,
        capacity=1.0,
        workers=args.workers,
    )
    elapsed = time.perf_counter() - started
    if not report["engineering_passed"]:
        raise RuntimeError("benchmark failed engineering checks; see batch report")
    worlds = []
    for group in report["groups"]:
        for item in group["worlds"]:
            world = read_json(args.output / item["path"])
            worlds.append(
                {
                    "group": group["group"],
                    "k": world["k"],
                    "digests": scientific_digests(world),
                    "cost": world["cost"],
                }
            )
    result = {
        "plan_sha256": plan["plan_sha256"],
        "wall_seconds": elapsed,
        "workers": args.workers,
        "source_sha256": canonical_hash(package_source_manifest()),
        "runtime_environment": runtime_environment_manifest(),
        "input_bundle_sha256": bundle["bundle_sha256"],
        "worlds": worlds,
        "mock_requests": report["logical_requests"],
        "real_llm_requests": 0,
        "formal_experiment": False,
    }
    if args.reference:
        old = read_json(args.reference)
        if old.get("plan_sha256") != plan["plan_sha256"] or any(
            canonical_hash(old[key]) != canonical_hash(result[key])
            for key in ("worlds", "mock_requests", "input_bundle_sha256")
        ):
            raise ValueError("workload, costs or scientific digests differ; cannot compare speed")
        result["speedup"] = old["wall_seconds"] / elapsed
    write_json(args.output / "benchmark.json", result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"worlds", "runtime_environment"}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
