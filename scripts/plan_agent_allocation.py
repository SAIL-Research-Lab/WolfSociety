#!/usr/bin/env python3
"""Plan frozen agent/controller identities offline; never execute a simulation.

Input: agents [{agent_id, community}], seed, allocation_mode, integer k_grid,
and coverages. Optional budget: warmup_days (10), observation_days (30),
daily_call_limit (2 or 4; default 2), condition_copies (1). Each condition copy
and coverage has its own warmup; only K branches within that configuration
share it. Community labels may be strings or integers, but not booleans.
Optional campaign_attempt_ceiling is a positive integer; absent/null means
unspecified, so no affordability comparison is made. Runtime limits are unchanged.

Example:
  python scripts/plan_agent_allocation.py --input population.json --output plan.json

This is an offline allocation artifact, not an executable runtime configuration.
The caller must supply real graph membership or label synthetic inputs honestly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wolfbench.society.allocation import build_plan, digest  # noqa: F401


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        payload = json.loads(
            args.input.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs
        )
        plan = build_plan(payload)
        # Exclusive creation protects prior evidence, including identical plans.
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "plan_sha256": plan["plan_sha256"],
                "planning_only": True,
                "real_model_calls": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
