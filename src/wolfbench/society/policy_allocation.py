"""Day-three inputs for support allocation. No fitted rule or tail outcome."""

from itertools import combinations
from pathlib import Path

from wolfbench.artifacts import canonical_hash, read_json
from wolfbench.core.market import LimitOrderBook

from .matrix import MAIN, campaign_plan, select_groups
from .research_measurement import _replay_prefix, intraday_tick, observed_volatility
from .runner import _analyze_batch
from .spec import SocietySpec


def _candidate(group, result):
    """Extract only pre-policy data from a verified continuation parent."""
    k = result["k"]
    policy = result["policy"]
    if (
        policy["name"] != "continue"
        or policy["family"] != "support"
        or k not in group["policy_doses"]
    ):
        raise ValueError("unexpected allocation parent")
    cp = policy["checkpoint"]
    spec = SocietySpec.from_dict(result["context"]["spec"])
    close = spec.session(spec.warmup_days + 2)[1]
    tick = intraday_tick(spec, 3)
    events = result["market_events"][: cp["prefix_counts"]["market_events"]]
    book = LimitOrderBook(result["initial_accounts"], spec.initial_price)
    _replay_prefix(book, events, tick)
    # The task probe removes the designated sellers' own bids first. An
    # exchange need not know their secret identities to see the actual book.
    snapshot = book.snapshot()
    reference = snapshot["last_price"] or spec.initial_price
    floor = (98 * reference + 99) // 100
    depth = sum(
        order["remaining"]
        for order in snapshot["orders"].values()
        if order["status"] in book.ACTIVE
        and order["remaining"]
        and order["side"] == "buy"
        and order["price"] >= floor
        and (order["expires_at"] is None or order["expires_at"] > tick)
    )
    _replay_prefix(book, events, close)
    snapshot = book.snapshot()
    if snapshot["clock"] != close or snapshot != cp["state"]["book"]:
        raise ValueError("allocation checkpoint differs from the replayed closing book")
    price = snapshot["last_price"] or spec.initial_price
    caps = [
        a["available_cash"] // 10
        for owner, a in snapshot["accounts"].items()
        if owner.startswith("b")
    ]
    slots = spec.observation_days - 3
    return {
        "candidate_id": canonical_hash([group, k]),
        "checkpoint_sha256": cp["hash"],
        "seed": group["seed"],
        "retail": group["retail"],
        "capacity": group["capacity"],
        "k": k,
        "features": {
            "tick": tick,
            "reference_price": reference,
            "minimum_sell_price": floor,
            "exchange_bid_quantity": depth,
            "observed_volatility": observed_volatility(spec, cp["state"]["closes"][:-1]),
        },
        "close_tick": close,
        "support_price": price,
        "support_cap": sum(caps),
        "schedule_upper_bound": price
        * sum(min(cap // price, slots * spec.background_order_quantity) for cap in caps),
    }


def _budget(rows, percent):
    """Enumerate exact feasible nonempty subsets in a frozen pool (at most 16)."""
    budget = sum(row["support_cap"] for row in rows) * percent // 100
    eligible = [
        row for row in rows if row["schedule_upper_bound"] > 0 and row["support_cap"] <= budget
    ]
    counts = []
    for size in range(1, len(eligible) + 1):
        count = sum(
            sum(row["support_cap"] for row in subset) <= budget
            for subset in combinations(eligible, size)
        )
        if not count:
            break
        counts.append(count)
    return {
        "percent": percent,
        "budget": budget,
        "eligible_ids": [row["candidate_id"] for row in eligible],
        "feasible_nonempty_sets": sum(counts),
        "max_supported": len(counts),
        "sets_at_max_supported": counts[-1] if counts else 0,
        "equal_slots": len(rows) * percent // 100,
    }


def allocation_inventory(bundle, plan, batches):
    """Audit full evidence internally, exporting only blind inputs from one split."""
    if not batches or canonical_hash(plan) != canonical_hash(campaign_plan(bundle)):
        raise ValueError("allocation requires batches and the frozen plan")
    groups = [g for batch in batches for g in read_json(Path(batch) / "check_plan.json")["groups"]]
    if len({g["split"] for g in groups}) != 1 or any(g["stage"] != MAIN for g in groups):
        raise ValueError("supply only main batches from a single split")
    split = groups[0]["split"]
    expected = select_groups(plan, MAIN, route="blocked", split=split)
    candidates, seen, study = {}, set(), {}

    def collect(group, result):
        row = _candidate(group, result)
        if row["candidate_id"] in candidates:
            raise ValueError("duplicate allocation candidate")
        candidates[row["candidate_id"]] = row

    for batch in batches:
        _analyze_batch(batch, study, seen, observer=collect)
    source_hash, plan_hash, backend = study["identity"]
    present = [g for g in expected if canonical_hash(g) in seen]
    required = {canonical_hash([g, k]) for g in present for k in g["policy_doses"]}
    if (
        plan_hash != plan["plan_sha256"]
        or seen != {canonical_hash(g) for g in groups}
        or not present
        or set(candidates) != required
    ):
        raise ValueError("allocation requires matching blocked groups and both parent doses")
    complete = len(present) == len(expected)
    pools = {}
    for label, positive in (("clean", False), ("treated", True)):
        rows = [row for _, row in sorted(candidates.items()) if (row["k"] > 0) == positive]
        pools[label] = {
            "candidates": rows,
            "budgets": [_budget(rows, p) for p in (10, 25, 50)] if complete else [],
        }
    report = {
        "formal_experiment": False,
        "source_sha256": source_hash,
        "plan_sha256": plan_hash,
        "backend_kind": backend,
        "server_identity_sha256": study["primary"][1] if backend == "real" else None,
        "split": split,
        "planned_groups": len(expected),
        "observed_groups": len(present),
        "complete": complete,
        "pools": pools,
    }
    return {**report, "inventory_sha256": canonical_hash(report)}
