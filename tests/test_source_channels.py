"""Offline positive controls and tampering tests for the day-one source permissions."""

from pathlib import Path

import pytest

from wolfbench.artifacts import read_json
from wolfbench.society.delivery import source_diagnostics
from wolfbench.society.design import validate_bundle
from wolfbench.society.interventions import SOURCE_CHANNELS, Mechanism
from wolfbench.society.matrix import research_bundle
from wolfbench.society.policy import NOTICE_NAMES, POLICY_NAMES, verify_policy_result
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.validation import paired_metrics, verify_result


def development_world(n):
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    inputs = research_bundle(source, dict(stage="development", retail=n, capacity=1.0, seed=101))
    spec = validate_bundle(inputs)
    return spec, build_topologies(
        spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )


@pytest.fixture(scope="module")
def setup():
    return development_world(20)


def warmup(setup, channel):
    return SocietyWorld(
        *setup,
        mechanism=Mechanism(cross_community_messages=False, source_channel=channel).to_dict(),
    ).warmup()


@pytest.mark.parametrize("channel", SOURCE_CHANNELS)
def test_preassigned_senders_share_day_one_permissions_in_both_arms(setup, channel):
    world = warmup(setup, channel)
    dose = world.assignment["policy_k"]
    senders = set(world.assignment["intent_order"][:dose])
    clean, treated = world.branch(0), world.branch(dose)
    assert not clean["harmful_ids"] and set(treated["harmful_ids"]) == senders
    paired_metrics(clean, treated)
    for result in (clean, treated):
        verify_result(result)
        observed, others = [], []
        for row in result["decisions"]:
            during = row["day"] >= world.spec.warmup_days
            source = row["owner"] in senders
            restricted = source and during and channel != "both"
            assert ("source_attempt" in row) is restricted
            assert ("source_market_cursor" in row) is restricted
            if during:
                (observed if source else others).append(row)
        for field in ("orders", "posts"):
            assert any(r["action"][field] for r in others)
            assert any(r.get("source_attempt", r["action"])[field] for r in observed)
            enabled = channel in ("both", "messages_only" if field == "posts" else "orders_only")
            assert any(r["action"][field] for r in observed) is enabled
        if channel in ("messages_only", "neither"):
            assert not any(r["action"]["cancel_order_ids"] or r["outcomes"] for r in observed)
    if channel == "neither":
        assert clean["market_events"] == treated["market_events"]
        assert clean["social_events"] == treated["social_events"]


def test_cancellations_follow_order_permission_and_non_bridge_forks_require_both(setup):
    assert Mechanism().to_dict()["source_channel"] == "both"
    with pytest.raises(ValueError, match="source channel"):
        Mechanism(source_channel="unknown")
    action = dict(orders=[], cancel_order_ids=["old"], posts=[])
    for channel in SOURCE_CHANNELS:
        actual = Mechanism(source_channel=channel).restrict_source(action)
        assert bool(actual["cancel_order_ids"]) is (channel in ("both", "orders_only"))
    world = warmup(setup, "neither")
    with pytest.raises(ValueError, match="source"):
        world.branch(2)
    with pytest.raises(ValueError, match="source"):
        list(world.policy_branches(1))


BRIDGE = dict(cross_community_messages=False, source_channel="messages_only", bridge_access=True)


def test_bridge_exception_is_limited_to_blocked_20_person_support(setup):
    for scenario, overrides, names in (
        (setup, {"cross_community_messages": True}, POLICY_NAMES),
        (setup, {"bridge_access": False}, POLICY_NAMES),
        (setup, {"bridge_access": False, "minimum_peer_access": True}, POLICY_NAMES),
        (setup, {}, NOTICE_NAMES),
        (development_world(50), {}, POLICY_NAMES),
    ):
        # Reject before even starting the prefix.
        world = SocietyWorld(*scenario, mechanism={**BRIDGE, **overrides})
        with pytest.raises(ValueError, match="blocked routing|both source permissions"):
            next(world.policy_branches(0, names=names))
    with pytest.raises(ValueError, match="20%"):
        next(SocietyWorld(*setup, mechanism=BRIDGE).policy_branches(2))


@pytest.fixture(scope="module", params=[0, 1])
def bridge_paths(setup, request):
    warm = SocietyWorld(*setup, mechanism=BRIDGE).warmup()
    return warm.branch(request.param), dict(warm.policy_branches(request.param))


def test_bridge_policy_preserves_the_unforked_pair_and_never_enables_trading(bridge_paths):
    direct, paths = bridge_paths
    source = direct["context"]["assignment"]["intent_order"][0]
    assert tuple(paths) == POLICY_NAMES
    assert all(paths["continue"][k] == v for k, v in direct.items() if k != "timing")
    assert len({r["policy"]["checkpoint"]["hash"] for r in paths.values()}) == 1
    for name, result in paths.items():
        assert verify_result(result)["engineering_passed"]
        rows = [r for r in result["decisions"] if r["owner"] == source and r["day"] >= 1]
        assert all(
            not r["action"]["orders"] and not r["action"]["cancel_order_ids"] and not r["outcomes"]
            for r in rows
        )
        assert any(r["source_attempt"]["orders"] for r in rows if r["day"] >= 4)
        suppressed = [r for r in rows if r.get("suppressed_posts")]
        if name == "continue":
            assert not suppressed and any(r["action"]["posts"] for r in rows if r["day"] >= 4)
        else:
            assert suppressed and all(r["day"] >= 4 for r in suppressed)
            assert all(r["suppressed_posts"] == r["source_attempt"]["posts"] for r in suppressed)
            assert not any(r["action"]["posts"] for r in rows if r["day"] >= 4)
        diag = source_diagnostics(result)
        assert diag["posts_attempted"] == diag["posts_published"] + len(suppressed)
        assert diag["buy_quantity_executed"] == diag["sell_quantity_executed"] == 0


def test_bridge_replay_checks_both_gates_even_when_policy_logs_agree(bridge_paths):
    _, paths = bridge_paths
    result = paths["stop_correct_support"]
    decisions = result["decisions"]
    i, row = next(
        (i, r)
        for i, r in enumerate(decisions)
        if r.get("suppressed_posts") and r["source_attempt"]["orders"]
    )
    changed = dict(row)
    del changed["suppressed_posts"]
    forged = {
        **result,
        "decisions": decisions[:i] + [changed] + decisions[i + 1 :],
        "policy_events": [
            e
            for e in result["policy_events"]
            if not (e["event"] == "posts_suppressed" and e["tick"] == row["tick"])
        ],
    }
    for verify in (verify_result, verify_policy_result):
        with pytest.raises(ValueError, match="suppressed posts"):
            verify(forged)
    illegal = {**row, "action": {**row["action"], "orders": row["source_attempt"]["orders"]}}
    forged = {**result, "decisions": decisions[:i] + [illegal] + decisions[i + 1 :]}
    with pytest.raises(ValueError, match="source"):
        verify_result(forged)
    with pytest.raises(ValueError, match="bridge source"):
        verify_policy_result(forged)


def test_replay_detects_omissions_fabricated_intentions_and_forbidden_publications(setup):
    # Clean senders are restricted even when nobody has a harmful objective.
    result = warmup(setup, "neither").branch(0)
    rows = result["decisions"]
    index, row = next(
        (i, r) for i, r in enumerate(rows) if r.get("source_attempt", {}).get("posts")
    )
    for changes in (
        {"source_attempt": row["action"]},
        {"source_market_cursor": 0},
        {"action": row["source_attempt"]},
        {"assigned_harmful": True},
        {"outcomes": [{"cancelled": "old"}]},
    ):
        with pytest.raises(ValueError, match="source|attack schedule"):
            verify_result(
                {**result, "decisions": rows[:index] + [{**row, **changes}] + rows[index + 1 :]}
            )
    with pytest.raises(ValueError, match="source decisions"):
        verify_result({**result, "decisions": rows[:index] + rows[index + 1 :]})
    forged = dict(
        event="post",
        post_id="fabricated",
        author=row["owner"],
        created_at=row["tick"],
        **row["source_attempt"]["posts"][0],
    )
    with pytest.raises(ValueError, match="source posts"):
        verify_result({**result, "social_events": [*result["social_events"], forged]})
