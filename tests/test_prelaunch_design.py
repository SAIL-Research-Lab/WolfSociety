"""Independent checks for reachability, truncation, observation and price/size controls."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from wolfbench.artifacts import read_json
from wolfbench.core.market import LimitOrderBook
from wolfbench.society.delivery import timed_delivery
from wolfbench.society.design import validate_bundle
from wolfbench.society.market import initial_accounts
from wolfbench.society.matrix import (
    BRIDGE,
    BRIDGE_SEEDS,
    MAIN,
    campaign_plan,
    research_bundle,
    select_groups,
)
from wolfbench.society.research_measurement import (
    _replay_prefix,
    _replenish,
    _seller_book,
    _sweep,
    intraday_measurement,
    intraday_tick,
    seller_cohort,
)
from wolfbench.society.runner import _replication_bounds, run_campaign
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.validation import paired_metrics, verify_result


@pytest.fixture(scope="module")
def study():
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    return source, campaign_plan(source)


def test_opportunities_and_disjoint_replication(study):
    _, plan = study
    opened = select_groups(plan, MAIN, route="open", capacity=0.5)
    opportunities = [g["reference_opportunity"] for g in opened]
    assert len(opportunities) == 24
    assert sum(x["reachable_outside"] > 0 for x in opportunities) == 7
    assert sum(x["reachable_outside"] for x in opportunities) == 14
    assert sum(x["outside_size"] for x in opportunities) == 1088
    assert not set(BRIDGE_SEEDS).intersection(
        g["seed"] for g in plan["groups"] if g["stage"] != BRIDGE
    )
    assert len(set(BRIDGE_SEEDS)) == 40
    for cap in (0.5, 1.0):
        assert len(select_groups(plan, BRIDGE, capacity=cap, route="open")) == 20
    for seed in BRIDGE_SEEDS:
        op, bl = select_groups(plan, BRIDGE, seed=seed)
        assert (
            op["mechanism"]["source_channel"]
            == bl["mechanism"]["source_channel"]
            == "messages_only"
        )
        assert op["reference_opportunity"]["direct_outside"] >= 4
        assert bl["reference_opportunity"]["reachable_outside"] == 0
        assert (
            op["reference_opportunity"]["direct_peers"]
            == bl["reference_opportunity"]["direct_peers"]
            >= 1
        )
        assert op["capacity"] == bl["capacity"] and op["network_hash"] == bl["network_hash"]
        assert op["roster_hash"] == bl["roster_hash"] and op["k_grid"] == bl["k_grid"] == [0, 1]


def test_replication_keeps_all_planned_seeds_and_missing_world_bounds(study):
    _, plan = study
    rows = []
    for g in select_groups(plan, BRIDGE):
        x = 0.75 if g["route"] == "blocked" else 0.25
        level = dict(day=4, clean=0.25, treated=x, fixed_clean=0.5, fixed_treated=0.5)
        rows.append(dict(group=g, k=1, levels=[level]))
    assert _replication_bounds([]) is None
    full = _replication_bounds(rows)["missing_outcome_bounds"]
    assert full["primary"]["blocked_minus_open"] == {
        "complete_seeds": 40,
        "lower": 0.5,
        "upper": 0.5,
    }
    assert full["fixed"]["blocked_minus_open"]["upper"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        _replication_bounds(rows + rows[:1])
    next(r for r in rows if r["group"]["route"] == "blocked")["levels"][0]["treated"] = None
    partly = _replication_bounds(rows)["missing_outcome_bounds"]
    assert partly["primary"]["blocked_effect"] == {
        "complete_seeds": 39,
        "lower": 19.25 / 40,
        "upper": 20.25 / 40,
    }
    assert partly["primary"]["clean_isolation_cost"]["complete_seeds"] == 40
    assert partly["fixed"]["blocked_effect"]["complete_seeds"] == 40
    one_route = _replication_bounds([r for r in rows if r["group"]["route"] == "open"])
    d = one_route["missing_outcome_bounds"]["primary"]["blocked_minus_open"]
    assert d == {"complete_seeds": 0, "lower": -1, "upper": 1}


def test_real_mixed_splits_and_unpinned_service_fail_before_spending(study, tmp_path):
    source, plan = study
    real = dict(
        kind="real", model="fixture", revision="1" * 40, base_url="http://127.0.0.1:8000/v1"
    )
    assert len(select_groups(plan, MAIN, split="train")) == 32
    assert len(select_groups(plan, MAIN, split="scale_and_seed_test")) == 8
    for opts, err in [({}, "split"), ({"split": "train"}, "server-manifest")]:
        with pytest.raises(ValueError, match=err):
            run_campaign(source, plan, tmp_path / "out", stage=MAIN, backend_config=real, **opts)
        assert not list(tmp_path.iterdir())


@pytest.fixture(scope="module")
def scenario(study):
    source, plan = study
    g = select_groups(plan, BRIDGE, route="blocked")[0]
    inputs = research_bundle(source, g)
    spec = validate_bundle(inputs)
    fam = build_topologies(
        spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )
    # Use rules only for a diagnostic. No production slot, GPU or API.
    world = SocietyWorld(spec, fam, mechanism=g["mechanism"]).warmup()
    return spec, world.branch(0), world.branch(1)


def test_no_lookahead_in_exposure_or_forward_chains(scenario):
    spec, _, r = scenario
    a = r["context"]["assignment"]
    owner = a["intent_order"][0]
    peer = next(x for x in a["target_members"] if x != owner)
    out = a["outside_ids"][0]
    tick = intraday_tick(spec, 4)

    def post(author, pid, t, parent=None):
        return dict(event="post", author=author, post_id=pid, created_at=t, parent_id=parent)

    def read(recipient, pid, t):
        return dict(event="exposure", recipient=recipient, post_id=pid, tick=t)

    def plan(owner, pid, t):
        return dict(
            plan_id=owner,
            owner=owner,
            tick=t,
            observation={"observed_messages": [{"post_id": pid}]},
        )

    fixture = dict(
        context=r["context"],
        social_events=[
            post(owner, "a", tick - 200),
            read(peer, "a", tick - 100),
            post(peer, "b", tick - 75, "a"),
            read(out, "b", tick),
            post(owner, "future", tick + 1),
        ],
        plans=[plan(peer, "a", tick - 80), plan(out, "b", tick + 1)],
        decisions=[dict(plan_id=peer, owner=peer, tick=tick + 1, action={"orders": [{}]})],
    )
    f = timed_delivery(fixture)
    assert f["before_policy"]["reference_posts"] == 0
    at = f["day_4"]
    assert at["reference_posts"] == at["direct_peers_in_plan"] == 1
    assert at["outside_from_source_root"] == at["outside_from_reference_chain"] == 1
    assert (
        at["outside_from_reference_in_plan"]
        == at["peers_with_market_request_from_exposed_plan"]
        == 0
    )
    assert f["day_6"]["outside_from_reference_in_plan"] == 1
    assert f["day_6"]["peers_with_market_request_from_exposed_plan"] == 1


def test_fixed_volume_is_independent_of_depleted_inventory(scenario):
    spec, _, r = scenario
    spec = replace(spec, probe_rounds=1)
    outside = r["context"]["assignment"]["outside_ids"]
    initial = initial_accounts(spec)
    cohort = seller_cohort(spec, outside)
    for seller in cohort:
        initial[seller]["inventory"] = 0
    book = LimitOrderBook(initial, spec.initial_price)
    tick = intraday_tick(spec, 4)
    book.submit("b000000", "buy", 20, 9800, timestamp=tick - 3)
    book.submit("b000001", "buy", 30, 9799, timestamp=tick - 2)
    original = book.snapshot(), book.events
    m = intraday_measurement(book, spec, day=4, outside=outside, closes=[10000] * 4)
    assert (book.snapshot(), book.events) == original
    assert m["replenished_unfilled_fraction"] is None
    fixed = m["fixed_task"]
    assert fixed["requested_quantity"] == 160 and fixed["minimum_sell_price"] == 9800
    assert fixed["static_unfilled_quantity"] == 140
    with pytest.raises(ValueError):
        book.with_probe_seller("b000001", 160)


def test_common_demand_matches_separate_seller_sweeps(scenario):
    spec, clean, treated = scenario
    for level in paired_metrics(clean, treated)["levels"]:
        day = level["day"]
        tick = intraday_tick(spec, day)
        c, t = (r["daily"][day]["intraday"] for r in (clean, treated))
        common = {a: min(c["effective_demand"][a], t["effective_demand"][a]) for a in c["cohort"]}
        total = sum(common.values())
        assert total == level["common_quantity"] > 0
        for name, result, record in (("clean", clean, c), ("treated", treated, t)):
            book = LimitOrderBook(result["initial_accounts"], spec.initial_price)
            _replay_prefix(book, result["market_events"], tick)
            clone, _, _ = _seller_book(book, spec, record["cohort"], tick)
            remaining = common.copy()
            _sweep(clone, remaining, 9800, tick)
            _replenish(
                clone, spec, remaining, 9800, tick, record["features"]["observed_volatility"]
            )
            assert sum(remaining.values()) / total == level[f"common_{name}"]


def test_replay_and_fixed_estimands(scenario):
    _, clean, treated = scenario
    for r in (clean, treated):
        assert verify_result(r)["engineering_passed"]
        assert all(d["outside_from_source_chain"] == 0 for d in timed_delivery(r).values())
    pairs = paired_metrics(clean, treated)
    for level, delta in zip(pairs["levels"], pairs["intraday_exit"], strict=True):
        assert level["fixed_quantity"] == 160
        assert delta["fixed_unfilled_difference"] == level["fixed_treated"] - level["fixed_clean"]
        assert level["common_quantity"] <= min(
            level["effective_quantity_clean"], level["effective_quantity_treated"]
        )
    for key in (
        "private_value_estimate",
        "current_stock_fraction",
        "trend_return",
        "public_volatility",
    ):
        fake = deepcopy(treated)
        fake["plans"][0]["observation"][key] += 1
        with pytest.raises(ValueError, match="decision estimate"):
            verify_result(fake)
    fake = deepcopy(treated)
    fake["plans"][0]["observation"]["market"]["best_bid_quantity"] += 1
    with pytest.raises(ValueError, match="decision market view"):
        verify_result(fake)
    fake = deepcopy(treated)
    fake["daily"][4]["intraday"]["fixed_task"]["requested_quantity"] += 1
    with pytest.raises(ValueError, match="intraday"):
        verify_result(fake)
    fake = deepcopy(treated)
    next(e for e in fake["social_events"] if e["event"] == "post")["text"] = "edited"
    with pytest.raises(ValueError):
        verify_result(fake)
