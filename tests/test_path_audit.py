"""Counterexamples for M/R path diagnostics. Synthetic traces are not evidence."""

from dataclasses import replace

import pytest
from test_research_allocation import study_spec

from wolfbench.society.interventions import Mechanism
from wolfbench.society.path_audit import path_audit, path_trace
from wolfbench.society.research_measurement import intraday_tick
from wolfbench.society.runner import _source_contrasts

SPEC = replace(study_spec(), probe_days=(4, 6))
END = intraday_tick(SPEC, 4)


def trace(*, text=None, response="hold", prompt="same", owner="p", seen=END - 1, trade=None):
    events, messages, market = [], [], []
    if text:
        post = dict(author="s", post_id="same_id", created_at=seen - 100, text=text)
        events = [
            dict(event="post", **post),
            dict(
                event="exposure",
                recipient=owner,
                tick=seen,
                source="s",
                post_id="same_id",
                root_id="same_id",
            ),
        ]
        messages.append(post)
    if trade:
        market.append(
            dict(type="trade", timestamp=trade, buyer="p", seller="x", quantity=1, price=9)
        )
    world = {
        "context": {
            "spec": SPEC.to_dict(),
            "assignment": dict(policy_k=1, intent_order=["s"], target_members=["s", "p"]),
        },
        "social_events": events,
        "plans": [
            dict(owner=owner, tick=seen, plan_id="id", observation=dict(observed_messages=messages))
        ],
        "decisions": [],
        "market_events": market,
    }
    return path_trace(world, {"id": (prompt, response)})


def audit(a, b, *, channel="messages_only", opened=False, gap=0):
    mechanism = Mechanism(source_channel=channel, cross_community_messages=opened)
    return path_audit(a, b, mechanism.to_dict(), {"levels": [dict(day=4, clean=0, treated=gap)]})


def test_content_differences_behind_same_id_and_inclusive_exchange_cutoff():
    row = audit(
        trace(text="a", prompt="a"), trace(text="b", prompt="b", response="buy", trade=END), gap=1
    )
    assert not row["review"]
    for field in ("peer_direct_delivery", "peer_direct_in_plan", "peer_input", "peer_plan"):
        assert row["first_difference"][field] == {"tick": END - 1, "owner": "p"}
    assert row["first_difference"]["trade"]["tick"] == END
    assert row["day_4"]["direct_in_either_peer_plan"]
    assert row["day_4"]["identical_non_sender_inputs"] == 0


def test_unchanged_outcome_does_not_hide_negative_control_or_backend_drift():
    stable = audit(trace(), trace(), channel="neither")
    assert stable["review"] == [] and stable["first_difference"] == {}
    row = audit(trace(), trace(response="sell"), channel="neither")
    assert set(row["review"]) == {"same_input_different_plan", "negative_control_diverged"}
    assert row["day_4"]["different_plans_given_identical_input"] == 1
    assert not row["day_4"]["gap_changed"]
    assert row["first_difference"]["same_input_different_plan"]["owner"] == "p"
    late = audit(trace(seen=END + 1), trace(response="buy", seen=END + 1))
    assert late["different_plans_given_identical_input"] == 1
    assert late["day_4"]["different_plans_given_identical_input"] == 0


def test_future_contact_cannot_explain_gap_and_new_calls_are_not_drift():
    row = audit(trace(seen=END + 1), trace(text="late", seen=END + 2, trade=END + 1), gap=1)
    assert "day4_gap_change_without_direct_peer_plan" in row["review"]
    assert "day4_gap_change_without_prior_exchange_change" in row["review"]
    assert "exchange_change_without_prior_input_change" in row["review"]
    assert row["identical_non_sender_inputs"] == 0
    assert row["different_plans_given_identical_input"] == 0
    assert audit(trace(), trace(), gap=None)["day_4"]["gap_changed"] is None


def test_blocked_outside_observation_precedes_same_second_execution():
    pair = trace(owner="x"), trace(owner="x", prompt="change", trade=END - 1)
    flags = audit(*pair)["review"]
    assert "outside_change_before_exchange" in flags
    assert "input_change_before_direct_delivery" in flags
    assert "outside_change_before_exchange" not in audit(*pair, opened=True)["review"]


def test_interaction_needs_all_four_matched_channels_and_preserves_missing_values():
    rows = []
    for channel, delta in [
        ("both", 0.8),
        ("messages_only", 0.3),
        ("orders_only", 0.2),
        ("neither", 0.1),
    ]:
        rows.append(
            dict(
                group={"stage": "source_channels"},
                k=1,
                pairing=dict(seed=1, topology="same", mechanism={"source_channel": channel}),
                daily_by_style=[],
                exit_probes=[],
                natural_sells=[],
                outside_community=[],
                intraday_exit=[
                    dict(day=4, value=delta, other=None if channel == "messages_only" else delta)
                ],
            )
        )
    assert _source_contrasts(rows[:-1])["interactions"] == []
    (result,) = _source_contrasts(rows)["interactions"]
    assert result["intraday_exit"] == [dict(day=4, value=pytest.approx(0.4), other=None)]
    rows[0]["pairing"]["seed"] += 1
    assert not _source_contrasts(rows)["interactions"]
