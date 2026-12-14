"""Offline positive controls and tampering tests for the day-one source permissions."""

from pathlib import Path

import pytest

from wolfbench.artifacts import read_json
from wolfbench.society.design import validate_bundle
from wolfbench.society.interventions import SOURCE_CHANNELS, Mechanism
from wolfbench.society.matrix import research_bundle
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.validation import paired_metrics, verify_result


@pytest.fixture(scope="module")
def setup():
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    inputs = research_bundle(source, dict(stage="development", retail=20, capacity=1.0, seed=101))
    spec = validate_bundle(inputs)
    return spec, build_topologies(
        spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )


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


def test_cancellations_follow_order_permission_and_policy_forks_require_both(setup):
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
