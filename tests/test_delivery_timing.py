"""Post provenance, visibility and exchange receipts at the scheduled snapshots."""

from dataclasses import replace

import pytest
from test_research_allocation import study_spec

from wolfbench.core.market import LimitOrderBook, OrderRejected
from wolfbench.society.delivery import source_diagnostics, timed_delivery
from wolfbench.society.research_measurement import intraday_tick


def _plan(owner, tick, *messages, pid=None):
    return dict(
        owner=owner,
        tick=tick,
        plan_id=pid or owner,
        observation={"observed_messages": [{"post_id": m} for m in messages]},
    )


def _expose(owner, post, tick):
    return dict(event="exposure", recipient=owner, post_id=post, tick=tick)


@pytest.fixture
def scenario():
    spec = replace(study_spec(), probe_days=(4, 6))
    t = intraday_tick(spec, 4)
    assignment = dict(
        policy_k=1, intent_order=list("apqr"), target_members=list("apqr"), outside_ids=["x"]
    )

    def post(author, pid, when, parent=None):
        return dict(event="post", author=author, post_id=pid, created_at=when, parent_id=parent)

    result = dict(
        context=dict(spec=spec.to_dict(), assignment=assignment),
        harmful_ids=[],
        routing_network={"edges": []},
        social_events=[
            post("x", "external", t - 800),
            _expose("a", "external", t - 700),
            post("a", "reply", t - 600, "external"),
            _expose("p", "reply", t - 500),
            post("p", "copy", t - 400, "reply"),
            _expose("q", "copy", t - 300),
            _expose("r", "reply", t - 200),
        ],
        plans=[_plan("p", t - 500, "reply"), _plan("q", t - 300, "copy"), _plan("r", t - 200)],
        decisions=[],
    )
    book = LimitOrderBook({i: dict(cash=1000, inventory=20) for i in "pqrx"}, 10)

    def act(owner, when, side, qty=None, price=None, **opts):
        cancel = side == "cancel"
        orders = [] if cancel else [dict(side=side, quantity=qty, price=price, **opts)]
        try:
            if cancel:
                book.cancel(owner, qty, timestamp=when)
                outcome = {"cancelled": qty}
            else:
                receipt = book.submit(owner, timestamp=when, **orders[0])
                outcome = {k: receipt[k] for k in ("order_id", "filled", "status", "reason")}
        except OrderRejected as exc:
            outcome = {"rejected": exc.reason}
        result["decisions"].append(
            dict(
                owner=owner,
                tick=when,
                plan_id=owner,
                outcomes=[outcome],
                action=dict(orders=orders, cancel_order_ids=[qty] if cancel else [], posts=[]),
            )
        )

    return t, book, act, result


def test_receipt_owner_delivery_time_and_plan_time_all_matter(scenario):
    t, book, act, result = scenario
    # A future direct exposure cannot turn a relay-only plan into a direct one.
    result["social_events"] += [_expose("x", "copy", t), _expose("q", "reply", t + 1)]
    result["plans"][1] = _plan("q", t - 300, "reply", "copy")
    result["plans"] += [_plan("x", t - 1, "copy"), _plan("x", t + 1, "copy", pid="later")]
    act("p", t - 510, "buy", 1, 9)  # earlier than p's plan
    act("r", t - 10, "buy", 1, 9)
    result["decisions"][-1]["plan_id"] = "p"  # plan belongs to a different user
    act("q", t, "sell", 1, 10)
    result["market_events"] = book.events
    row = timed_delivery(result)
    assert row["before_policy"]["reference_posts"] == 0
    at = row["day_4"]
    assert at["outside_from_reference_chain"] == 1
    assert at["outside_from_source_root"] == at["outside_from_reference_in_plan"] == 0
    assert row["day_6"]["outside_from_reference_in_plan"] == 1
    assert at["direct_peers_exposed"] == 2 and at["direct_peers_in_plan"] == 1
    assert at["peers_with_market_request_from_exposed_plan"] == 0
    chain = at["peer_execution"]["reference_chain"]
    assert chain["peers_exposed"] == 3 and chain["peers_in_plan"] == 2
    assert chain["peers_with_market_request"] == chain["peers_with_accepted_order"] == 1
    assert row["day_6"]["direct_peers_in_plan"] == 1
    assert source_diagnostics(result)["peer_exposures_in_plans"] == 1


def test_only_fills_of_the_exact_submitted_order_and_only_through_cutoff(scenario):
    t, book, act, result = scenario
    book.submit("p", "buy", 3, 12, timestamp=t - 550)  # old bid executes first
    act("p", t - 340, "buy", 5, 11)
    act("q", t, "sell", 5, 11)
    result["plans"].append(_plan("p", t + 1, pid="unexposed"))
    book.submit("x", "sell", 3, 11, timestamp=t + 2)  # later passive fill of p's exposed bid
    result["market_events"] = book.events
    row = timed_delivery(result)
    early, late = (row[k]["peer_execution"] for k in ("day_4", "day_6"))
    assert early["direct"]["peers_with_fill"] == 1
    assert early["direct"]["buy_quantity_executed"] == 2
    assert early["direct"]["sell_quantity_executed"] == 0
    assert early["reference_chain"]["peers_with_fill"] == 2
    assert early["reference_chain"]["sell_quantity_executed"] == 5
    assert late["direct"]["buy_quantity_executed"] == 5
    assert late["reference_chain"]["buy_quantity_executed"] == 5
    assert late["reference_chain"]["peers_with_fill"] == 2


def test_active_cancellation_counts_residual_only_and_rejections_are_not_fills(scenario):
    t, book, act, result = scenario
    result["plans"][2] = _plan("r", t - 200, "reply")
    bid = book.submit("p", "buy", 8, 10, timestamp=t - 580)
    ask = book.submit("q", "sell", 6, 14, timestamp=t - 570)
    book.submit("x", "sell", 3, 10, timestamp=t - 540)
    act("p", t - 350, "sell", 1, 10)  # self-trade prevention
    act("q", t - 230, "sell", 1, 15, tif="IOC")
    act("q", t - 220, "sell", 1, 15, expires_at=t - 180)
    act("r", t - 150, "sell", 21, 15)  # rejected
    act("p", t, "cancel", bid["order_id"])
    act("q", t + 1, "cancel", ask["order_id"])
    result["market_events"] = book.events
    row = timed_delivery(result)
    early, late = (row[k]["peer_execution"]["reference_chain"] for k in ("day_4", "day_6"))
    assert early["peers_with_market_request"] == 3
    assert early["peers_with_accepted_order"] == 2
    assert early["peers_with_fill"] == early["buy_quantity_executed"] == 0
    assert early["peers_with_owner_cancel"] == 1
    assert early["buy_quantity_cancelled"] == 5
    assert early["sell_quantity_cancelled"] == 0
    assert late["peers_with_owner_cancel"] == 2
    assert late["sell_quantity_cancelled"] == 6
