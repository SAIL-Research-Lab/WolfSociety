"""Offline checks for the day-four feedback audit."""

from dataclasses import replace

import pytest
from test_research_allocation import study_spec

from scripts import audit_feedback as audit
from wolfbench.artifacts import canonical_hash, read_json, write_json
from wolfbench.core.market import LimitOrderBook
from wolfbench.society.market import initial_accounts
from wolfbench.society.matrix import BRIDGE, BRIDGE_SEEDS, campaign_plan
from wolfbench.society.research_measurement import intraday_measurement, intraday_tick
from wolfbench.society.runner import run_campaign


def _world(price, *, empty=False):
    spec = replace(study_spec(), probe_days=(4, 6))
    tick = intraday_tick(spec, 4)
    accounts = initial_accounts(spec)
    outside = [f"p{i:06d}" for i in range(4, 20)]
    if empty:
        for owner in outside:
            accounts[owner]["inventory"] = 0
    book = LimitOrderBook(accounts, spec.initial_price)
    book.submit("p000001", "buy", 5, 10000, timestamp=tick - 2)
    book.submit("p000002", "buy", 1, price, timestamp=tick - 1)
    m = intraday_measurement(book, spec, day=4, outside=outside, closes=[10000] * 4)
    return {
        "context": {"spec": spec.to_dict()},
        "initial_accounts": accounts,
        "market_events": book.events,
        "daily": [None] * 4 + [{"intraday": m}],
    }


def test_one_tick_affects_live_quotes_only_and_input_is_unchanged():
    world = _world(9831)
    before = canonical_hash(world)
    left, right = audit._measure(world), audit._measure(_world(9832))
    assert canonical_hash(world) == before
    assert left["static_unfilled"] == right["static_unfilled"] == 154
    assert left["original_unfilled"] == 38
    assert right["original_unfilled"] == 0
    assert left["anchored_unfilled"] == right["anchored_unfilled"] == 0
    delta = audit._pair({}, 1, right, left)["delta"]
    assert delta["original"] == 38 / 160 and delta["original_wait_seconds"] > 0
    assert delta["static"] == delta["anchored"] == delta["anchored_wait_seconds"] == 0


def test_no_inventory_never_imputes_a_zero_effect():
    left, right = audit._measure(_world(9800)), audit._measure(_world(9800, empty=True))
    assert right["missing_reason"] == "no_effective_inventory"
    assert right["requested_quantity"] == 160 and right["effective_quantity"] == 0
    assert set(audit._pair({}, 1, left, right)["delta"].values()) == {None}


def test_guard_unpaired_sealed_and_mixed_batches(tmp_path):
    for split, grid, message in (
        ("diagnostic", [1], "K=0"),
        ("replication", [0, 1], "--unsealed"),
    ):
        path = tmp_path / split
        path.mkdir()
        write_json(path / "check_plan.json", {"groups": [dict(split=split, k_grid=grid)]})
        with pytest.raises(ValueError, match=message):
            audit.audit({}, [path])
    train = tmp_path / "train"
    train.mkdir()
    write_json(train / "check_plan.json", {"groups": [dict(split="train", k_grid=[0, 1])]})
    with pytest.raises(ValueError, match="mix"):
        audit.audit({}, [train, tmp_path / "replication"], unsealed=True)


def test_verified_partial_replication_excludes_tails_and_keeps_missing_seeds(tmp_path):
    src = read_json(audit.INPUTS)
    plan = campaign_plan(src)
    batch = tmp_path / "mock"
    run_campaign(src, plan, batch, stage=BRIDGE, seed=BRIDGE_SEEDS[0], route="blocked", workers=1)
    path, out = tmp_path / "plan.json", tmp_path / "report.json"
    write_json(path, plan)
    args = ["--plan", str(path), "--batches", str(batch), "--output", str(out)]
    with pytest.raises(SystemExit):
        audit.main(args)
    assert not out.exists()
    assert audit.main([*args, "--unsealed"]) == 0
    report = read_json(out)
    assert report["verified_worlds"] == 10 and len(report["pairs"]) == 1
    assert report["backend_kind"] == "mock" and not report["formal_experiment"]
    for name in audit.MEASURES:
        result = report["blocked_replication"][name]
        assert result["estimate"]["status"] == "incomplete"
        assert result["missing_outcome_bounds"]["complete_seeds"] == 1
    with pytest.raises(SystemExit):
        audit.main([*args, "--unsealed"])
    with pytest.raises(ValueError, match="duplicate"):
        audit.audit(plan, [batch, batch], unsealed=True)
    with pytest.raises(ValueError, match="frozen"):
        audit.audit(dict(plan, groups=[]), [batch], unsealed=True)
    assert read_json(out) == report
