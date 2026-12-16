"""The forecast inventory must not be a side channel for policy outcomes."""

import json
from pathlib import Path

import pytest

from wolfbench.artifacts import canonical_hash, read_json
from wolfbench.core.market import LimitOrderBook
from wolfbench.society.market import initial_accounts
from wolfbench.society.matrix import (
    BRIDGE,
    BRIDGE_SEEDS,
    CALIBRATION,
    MAIN,
    campaign_plan,
    research_bundle,
    select_groups,
)
from wolfbench.society.policy_allocation import _budget, _candidate, allocation_inventory
from wolfbench.society.runner import run_campaign
from wolfbench.society.spec import SocietySpec


@pytest.fixture(scope="module")
def study():
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    return source, campaign_plan(source)


def test_four_candidates_do_not_imply_four_feasible_choices():
    rows = [
        dict(candidate_id=i, support_cap=cap, schedule_upper_bound=cap // 3)
        for i, cap in enumerate((150, 300, 150, 300))
    ]
    assert _budget(rows, 10)["feasible_nonempty_sets"] == 0
    assert _budget(rows, 25) == {
        "percent": 25,
        "budget": 225,
        "eligible_ids": [0, 2],
        "feasible_nonempty_sets": 2,
        "max_supported": 1,
        "sets_at_max_supported": 2,
        "equal_slots": 1,
    }
    assert _budget(rows, 50)["feasible_nonempty_sets"] == 9
    rows[2]["schedule_upper_bound"] = 0
    assert _budget(rows, 25)["eligible_ids"] == [0]


def test_parent_uses_exchange_depth_and_only_pre_fork_resources(study):
    source, plan = study
    g = select_groups(plan, MAIN, route="blocked", split="train")[0]
    spec = SocietySpec.from_dict(research_bundle(source, g)["spec"])
    initial = initial_accounts(spec)
    book = LimitOrderBook(initial, spec.initial_price)
    close = spec.session(3)[1]
    tick = close - 1800
    book.submit("p000000", "buy", 10, 9999, timestamp=tick - 10, expires_at=close)
    book.submit("b000000", "buy", 20, 9999, timestamp=tick - 10, expires_at=tick)
    withdrawn = book.submit("b000001", "buy", 10, 9999, timestamp=tick - 9, expires_at=close)
    book.cancel("b000001", withdrawn["order_id"], timestamp=tick - 1)
    book.submit("p000001", "buy", 30, 9800, timestamp=tick, expires_at=close)
    book.submit("p000002", "buy", 40, 9799, timestamp=tick, expires_at=close)
    book.submit("p000003", "buy", 50, 9999, timestamp=tick + 1, expires_at=close)
    book.expire(close)
    checkpoint = {
        "state": {"book": book.snapshot(), "closes": [10000] * 4},
        "prefix_counts": {"market_events": book.event_count},
        "hash": "fixture",
    }
    result = {
        "policy": {"checkpoint": checkpoint, "family": "support", "name": "continue"},
        "k": 0,
        "initial_accounts": initial,
        "context": {"spec": spec.to_dict()},
        "market_events": book.events,
    }
    row = _candidate(g, result)
    assert row["features"]["exchange_bid_quantity"] == 40
    assert row["features"]["tick"] == tick
    assert row["support_cap"] == 3_000_000
    assert row["schedule_upper_bound"] == 900_000
    result["market_events"].append({"secret": 99})
    result["policy_cost"] = {"secret": 42}
    assert _candidate(g, result) == row
    checkpoint["state"]["book"]["accounts"]["b000000"]["available_cash"] += 100
    with pytest.raises(ValueError, match="replayed closing book"):
        _candidate(g, result)


@pytest.mark.parametrize(
    "stage, seed, split, planned, prefix",
    [
        (MAIN, 5001, "train", 16, ""),
        (BRIDGE, BRIDGE_SEEDS[16], "replication", 40, "block_3_"),
    ],
)
def test_inventory_replays_both_parents_but_withholds_partial_pool_budgets(
    study, tmp_path, stage, seed, split, planned, prefix
):
    batch = tmp_path / "batch"
    run_campaign(
        *study, batch, stage=stage, route="blocked", retail=20, seed=seed, capacity=0.5, workers=1
    )
    report = allocation_inventory(*study, [batch])
    assert report.pop("inventory_sha256") == canonical_hash(report)
    assert not report["complete"] and not report["formal_experiment"]
    assert report["planned_groups"] == planned and report["observed_groups"] == 1
    assert report["backend_kind"] == "mock" and report["split"] == split
    assert sum(len(p["candidates"]) for p in report["pools"].values()) == 2
    assert all(p["budgets"] == [] for p in report["pools"].values())
    for k, name in enumerate(("clean", "treated")):
        pool = report["pools"][prefix + name]
        (row,) = pool["candidates"]
        support = read_json(next(batch.glob(f"*/k{k}-stop_correct_support.json.zst")))["policy"]
        assert row["k"] == k and row["checkpoint_sha256"] == support["checkpoint"]["hash"]
        assert row["support_cap"] == sum(support["support_caps"].values())
    for field in ("gain", "cost", "latent", "unfilled", "demand", "messages", str(tmp_path)):
        assert field not in json.dumps(report)
    with pytest.raises(ValueError, match="duplicate"):
        allocation_inventory(*study, [batch, batch])
    next(batch.glob("*/k1-stop_support.json.zst")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="raw artifact"):
        allocation_inventory(*study, [batch])


@pytest.mark.parametrize(
    "selections",
    [
        [(MAIN, "train"), (MAIN, "validation")],
        [(MAIN, "train"), (BRIDGE, "replication")],
        [(CALIBRATION, "diagnostic")],
    ],
)
def test_inventory_refuses_split_or_stage_mixing_and_calibration(study, tmp_path, selections):
    plan = study[1]
    groups = [
        select_groups(plan, stage, route="blocked", split=split)[0] for stage, split in selections
    ]
    (tmp_path / "check_plan.json").write_text(json.dumps({"groups": groups}))
    with pytest.raises(ValueError, match="single split"):
        allocation_inventory(*study, [tmp_path])


def test_replication_blocks_are_fixed_and_only_budgeted_together(study, tmp_path, monkeypatch):
    source, plan = study
    groups = select_groups(plan, BRIDGE, route="blocked")[::-1]
    batches = [tmp_path / "first", tmp_path / "last"]
    for path, batch in zip(batches, (groups[:-1], groups[-1:]), strict=True):
        path.mkdir()
        (path / "check_plan.json").write_text(json.dumps({"groups": batch}))

    def synthetic_parents(batch, audit, seen, *, observer):
        audit["identity"] = ("fixture", plan["plan_sha256"], "mock")
        for group in read_json(batch / "check_plan.json")["groups"]:
            seen.add(canonical_hash(group))
            spec = SocietySpec.from_dict(research_bundle(source, group)["spec"])
            initial = initial_accounts(spec)
            book = LimitOrderBook(initial, spec.initial_price)
            book.expire(spec.session(3)[1])
            checkpoint = {
                "state": {"book": book.snapshot(), "closes": [spec.initial_price] * 4},
                "prefix_counts": {"market_events": book.event_count},
                "hash": "fixture",
            }
            for k in group["policy_doses"]:
                observer(
                    group,
                    {
                        "policy": {
                            "checkpoint": checkpoint,
                            "family": "support",
                            "name": "continue",
                        },
                        "k": k,
                        "initial_accounts": initial,
                        "context": {"spec": spec.to_dict()},
                        "market_events": book.events,
                    },
                )

    monkeypatch.setattr("wolfbench.society.policy_allocation._analyze_batch", synthetic_parents)
    partial = allocation_inventory(*study, batches[:1])
    assert not partial["complete"] and partial["observed_groups"] == 39
    assert len(partial["pools"]["block_1_clean"]["candidates"]) == 7
    assert len(partial["pools"]["block_5_clean"]["candidates"]) == 8
    assert all(not p["budgets"] for p in partial["pools"].values())
    report = allocation_inventory(*study, batches)
    assert report["complete"] and report["observed_groups"] == 40
    assert len(report["pools"]) == 10
    assert report == allocation_inventory(*study, batches[::-1])
    for block in range(5):
        for k, name in enumerate(("clean", "treated")):
            pool = report["pools"][f"block_{block + 1}_{name}"]
            rows = pool["candidates"]
            assert {r["seed"] for r in rows} == set(BRIDGE_SEEDS[8 * block : 8 * block + 8])
            assert sorted(r["capacity"] for r in rows) == [0.5] * 4 + [1.0] * 4
            assert all(r["k"] == k for r in rows)
            assert [
                (
                    b["percent"],
                    b["budget"],
                    len(b["eligible_ids"]),
                    b["feasible_nonempty_sets"],
                    b["max_supported"],
                    b["sets_at_max_supported"],
                )
                for b in pool["budgets"]
            ] == [
                (10, 3_600_000, 4, 4, 1, 4),
                (25, 9_000_000, 8, 34, 3, 4),
                (50, 18_000_000, 8, 149, 5, 4),
            ]
