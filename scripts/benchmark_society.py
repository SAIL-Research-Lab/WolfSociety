"""CPU benchmark with complete trajectories and normalized scientific digests.

Only the transport is mocked. Simulation, in-run audit and artifact writes are
timed; post-run digest calculation is excluded. This cannot benchmark a GPU.
"""

import argparse
import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

from wolfbench.artifacts import (
    canonical_hash,
    package_source_manifest,
    read_json,
    runtime_environment_manifest,
    write_json,
)
from wolfbench.society.autonomy import DecisionProtocol
from wolfbench.society.design import autonomy_pilot_bundle
from wolfbench.society.runner import run_checks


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
            "final_snapshot",
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("examples/stock_society_inputs.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--full", action="store_true", help="200 retail, 10+30 days; otherwise 20, 1+6"
    )
    parser.add_argument(
        "--profile", action="store_true", help="adds profiler overhead; report separately"
    )
    args = parser.parse_args()
    bundle = read_json(args.inputs)
    if not args.full:
        bundle = autonomy_pilot_bundle(bundle)
    group = {
        "topology": "baseline",
        "seed": 101,
        "k_grid": [0, 40] if args.full else [0, 4],
        "llm_count": 6,
        "llm_daily_limit": 2,
        "attack": "open",
        "decision_protocol": DecisionProtocol(
            mode="autonomous", strategy_guidance="open", cognition={}
        ).to_dict(),
    }
    profiler = cProfile.Profile()
    if args.profile:
        profiler.enable()
    started = time.perf_counter()
    report = run_checks(
        bundle,
        [group],
        args.output,
        workers=1,
        backend_config={"kind": "mock", "budget_path": str(args.output) + ".db"},
    )
    elapsed = time.perf_counter() - started
    # Exclude the later, deliberately expensive full-evidence digest calculation.
    peak_rss = None
    if sys.platform in ("darwin", "linux"):
        import resource

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "linux":
            peak_rss *= 1024
    if args.profile:
        profiler.disable()
        profiler.dump_stats(str(args.output) + ".prof")
        with Path(str(args.output) + ".profile.txt").open("x") as stream:
            pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(
                45
            )
    if not report["engineering_passed"]:
        raise RuntimeError("benchmark failed engineering checks; see batch report")
    worlds = []
    for item in report["groups"][0]["worlds"]:
        path = args.output / item["path"]
        world = read_json(path)
        worlds.append(
            {
                "k": world["k"],
                "digests": scientific_digests(world),
                "cost": world["cost"],
                "timing": world["timing"],
                "compressed_bytes": path.stat().st_size,
            }
        )
        del world
    write_json(
        args.output / "benchmark.json",
        {
            "wall_seconds": elapsed,
            "simulation_peak_rss_bytes": peak_rss,
            "profiled": args.profile,
            "full": args.full,
            "source_sha256": canonical_hash(package_source_manifest()),
            "runtime_environment": runtime_environment_manifest(),
            "input_bundle_sha256": bundle["bundle_sha256"],
            "worlds": worlds,
            "shared_warmup_cost": report["groups"][0]["shared_warmup_cost"],
            "real_llm_requests": 0,
            "formal_experiment": False,
        },
    )
    print(json.dumps({"wall_seconds": elapsed, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
