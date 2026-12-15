"""Audit the exogenous schedule even when changing it leaves exchange receipts intact."""

from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

from wolfbench.artifacts import read_json
from wolfbench.core.market import LimitOrderBook
from wolfbench.society.design import validate_bundle
from wolfbench.society.interventions import Mechanism
from wolfbench.society.matrix import research_bundle
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.validation import (
    _verify_observation_cursors,
    _verify_schedule,
    verify_result,
)


@pytest.fixture(scope="module")
def scenario():
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    inputs = research_bundle(source, dict(stage="development", retail=50, seed=101, capacity=0.5))
    spec = validate_bundle(inputs)
    family = build_topologies(
        spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )
    mechanism = Mechanism(
        cross_community_messages=False, bridge_access=True, source_channel="messages_only"
    )
    world = SocietyWorld(spec, family, mechanism=mechanism.to_dict()).warmup()
    result = world.branch(0)
    _verify_schedule(result, spec, world.traders)
    return result, spec, world.traders


@pytest.mark.parametrize("field", ["sequence", "tick"])
def test_background_schedule_requires_exact_time_and_slot(scenario, field):
    result, _, _ = scenario
    rows = result["background_quote_records"].copy()
    # Same buy/sell parity, unchanged account, plausible in-session timestamp.
    rows[0] = {**rows[0], field: rows[0][field] + 2}
    with pytest.raises(ValueError, match="seeded schedule"):
        verify_result({**result, "background_quote_records": rows})


def test_partition_preserves_the_original_background_actor_wakes(scenario):
    result, spec, _ = scenario
    spec = replace(spec, n_background=1)
    rows = [r for r in result["background_quote_records"] if r["owner"] == "b000004"]
    subset = dict(background_quote_records=rows, belief_observations=[], plans=[], decisions=[])
    _verify_schedule(subset, spec, {}, background_ids=["b000004"])
    with pytest.raises(ValueError, match="seeded schedule"):
        _verify_schedule(subset, spec, {})


def test_idle_wake_and_its_decision_cannot_move_together(scenario):
    result, _, traders = scenario
    wakes = result["belief_observations"].copy()
    actions = result["decisions"].copy()
    idle = {
        (row["owner"], row["tick"]): i
        for i, row in enumerate(actions)
        if not any(row["action"].values()) and "source_attempt" not in row
    }
    for i, wake in enumerate(wakes):
        if wake["day"] != 1 or wake["replanned"] or wake["delivered_messages"]:
            continue
        owner = wake["owner"]
        due = wake["tick"] + traders[owner].profile.reaction_delay_seconds
        if (owner, due) in idle:
            j = idle[owner, due]
            wakes[i] = {**wake, "tick": wake["tick"] + 1}
            actions[j] = {**actions[j], "tick": due + 1}
            break
    else:
        pytest.fail("fixture has no idle observation")
    with pytest.raises(ValueError, match="seeded schedule"):
        verify_result({**result, "belief_observations": wakes, "decisions": actions})


def test_trigger_labels_are_checked_against_the_actual_wake(scenario):
    result, _, _ = scenario
    plans = result["plans"].copy()
    assert tuple(plans[0]["triggers"]) == ("new_session",)
    plans[0] = {**plans[0], "triggers": ["messages"]}
    with pytest.raises(ValueError, match="planning triggers"):
        verify_result({**result, "plans": plans})


def test_deleting_a_later_trigger_and_its_plan_is_not_an_idle_wake(scenario):
    result, _, _ = scenario
    wakes = result["belief_observations"].copy()
    i, plan = next(
        (i, p) for i, p in enumerate(result["plans"]) if "new_session" not in p["triggers"]
    )
    j = next(
        j for j, w in enumerate(wakes) if (w["tick"], w["owner"]) == (plan["tick"], plan["owner"])
    )
    wakes[j] = {**wakes[j], "replanned": False}
    plans = result["plans"][:i] + result["plans"][i + 1 :]
    with pytest.raises(ValueError, match="planning triggers"):
        verify_result({**result, "plans": plans, "belief_observations": wakes})


@pytest.mark.parametrize(
    "field", ["belief_observations", "plans", "decisions", "background_quote_records"]
)
def test_same_tick_priority_and_trailing_rows_are_verified(scenario, field):
    result, spec, traders = scenario
    rows = result[field].copy()
    i = next(i for i, (a, b) in enumerate(pairwise(rows)) if a["tick"] == b["tick"])
    rows[i], rows[i + 1] = rows[i + 1], rows[i]
    with pytest.raises(ValueError, match="seeded schedule"):
        _verify_schedule({**result, field: rows}, spec, traders)
    with pytest.raises(ValueError, match="extra record"):
        _verify_schedule({**result, field: [*result[field], rows[-1]]}, spec, traders)


def test_execution_cannot_reuse_a_superseded_plan(scenario):
    result, spec, traders = scenario
    actions = result["decisions"].copy()
    seen = {}
    for i, row in enumerate(actions):
        key = (row["owner"], row["day"])
        previous = seen.setdefault(key, row["plan_id"])
        if row["plan_id"] != previous:
            actions[i] = {**row, "plan_id": previous}
            break
    with pytest.raises(ValueError, match="current plan"):
        _verify_schedule({**result, "decisions": actions}, spec, traders)


def test_unchanged_top_of_book_does_not_authorize_seeing_a_later_order(scenario):
    result, _, _ = scenario
    plans = result["plans"].copy()
    i = next(i for i, p in enumerate(plans) if p["owner"] == "p000021" and p["tick"] == 38417)
    observation = plans[i]["observation"].copy()
    cursor = observation["experience_ledger_cursor"]
    events = result["market_events"][cursor : cursor + 2]
    assert [e["timestamp"] for e in events] == [38417, 38417]
    observation["experience_ledger_cursor"] += 2
    plans[i] = {**plans[i], "observation": observation}
    with pytest.raises(ValueError, match="same-second observation priority"):
        verify_result({**result, "plans": plans})


def test_observation_includes_expiries_and_support_but_not_ordinary_quotes():
    book = LimitOrderBook({a: dict(cash=1000, inventory=10) for a in ("p", "b")}, 100)
    book.submit("p", "sell", 1, 105, timestamp=1, expires_at=3)
    book.expire(3)
    before = book.event_count
    bid = book.submit("b", "buy", 1, 100, timestamp=3)
    ids = {bid["order_id"]}
    at = book.event_count
    book.submit("p", "sell", 1, 100, timestamp=3)

    def record(cursor):
        return {"tick": 3, "observation": {"experience_ledger_cursor": cursor}}

    _verify_observation_cursors([record(at), record(at)], book.events, ids)
    for cursor in (before, book.event_count):
        with pytest.raises(ValueError, match="same-second observation priority"):
            _verify_observation_cursors([record(cursor)], book.events, ids)
