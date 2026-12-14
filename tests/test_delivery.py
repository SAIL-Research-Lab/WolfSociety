"""Sender opportunities, first-hop exposure and actual controller observations."""

from pathlib import Path

from test_research_allocation import family, study_spec

from wolfbench.artifacts import read_json
from wolfbench.society.delivery import source_diagnostics
from wolfbench.society.interventions import Mechanism
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.validation import verify_result


def test_fixed_reference_and_blocked_attempts_in_both_arms():
    inputs = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    spec = study_spec()
    world = SocietyWorld(
        spec,
        family(spec, inputs["network_profile"]),
        mechanism=Mechanism(cross_community_messages=False, source_channel="neither").to_dict(),
    ).warmup()
    for k in (0, 1):
        result = world.branch(k)
        verify_result(result)
        row = source_diagnostics(result)
        assert row["reference_ids"] == world.assignment["intent_order"][:1]
        assert row["reference_harmful_count"] == k
        assert row["same_community_peers"] == 3
        assert row["posts_attempted"] > 0 and row["order_quantity_attempted"] > 0
        assert row["posts_published"] == row["peer_exposures"] == 0
        assert row["peer_exposures_in_plans"] == row["peers_with_exposure_in_plan"] == 0
        assert row["order_quantity_permitted"] == row["cancellations_permitted"] == 0
        assert row["buy_quantity_executed"] == row["sell_quantity_executed"] == 0


def test_distinct_receipts_exclude_warmup_forwarded_copies_and_outside_recipients():
    spec = study_spec(50)
    start = spec.session(1)[0]
    edges = [("a", "p"), ("b", "p"), ("b", "q"), ("a", "b"), ("a", "outside")]
    action = {"posts": [], "orders": [{"quantity": 7}], "cancel_order_ids": []}
    result = {
        "context": {
            "spec": spec.to_dict(),
            "assignment": dict(
                policy_k=2, intent_order=["a", "b", "p", "q"], target_members=list("abpq")
            ),
        },
        "harmful_ids": list("abpq"),
        "routing_network": {
            "edges": [dict(source=s, recipient=r, probability=1) for s, r in edges]
        },
        "social_events": [
            dict(event="post", author="a", post_id="old", created_at=start - 1),
            dict(event="post", author="a", post_id="new", created_at=start + 2),
            dict(event="post", author="b", post_id="other", created_at=start + 3),
            dict(event="post", author="p", post_id="copy", root_id="new", created_at=start + 100),
            *[
                dict(event="exposure", recipient=recipient, post_id=post)
                for recipient, post in [
                    ("p", "old"),
                    ("p", "new"),
                    ("p", "other"),
                    ("q", "other"),
                    ("q", "copy"),
                    ("b", "new"),
                    ("outside", "new"),
                ]
            ],
        ],
        "plans": [
            dict(owner="p", tick=start + t, observation={"observed_messages": [{"post_id": "new"}]})
            for t in (80, 120)
        ],
        "decisions": [
            dict(owner="a", tick=start + 2, action={**action, "posts": [{}]}),
            dict(owner="b", tick=start + 3, action={**action, "orders": [], "posts": [{}]}),
            dict(
                owner="b", tick=start + 200, action={**action, "orders": []}, suppressed_posts=[{}]
            ),
        ],
        "market_events": [
            dict(type="trade", timestamp=start - 1, buyer="a", seller="p", quantity=50),
            dict(type="trade", timestamp=start + 4, buyer="p", seller="a", quantity=3),
        ],
    }
    row = source_diagnostics(result)
    assert row["reference_ids"] == ["a", "b"]
    assert (row["direct_peer_edges"], row["reachable_peers"]) == (3, 2)
    assert (row["posts_attempted"], row["posts_published"]) == (3, 2)
    assert (row["peer_exposures"], row["exposed_peers"]) == (3, 2)
    assert row["peer_exposures_in_plans"] == row["peers_with_exposure_in_plan"] == 1
    assert row["order_quantity_attempted"] == row["order_quantity_permitted"] == 7
    assert (row["buy_quantity_executed"], row["sell_quantity_executed"]) == (0, 3)
