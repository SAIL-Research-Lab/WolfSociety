import json

import pytest

from wolfbench.core.market import LimitOrderBook, OrderRejected
from wolfbench.society.breadth import natural_breadth, paired_breadth
from wolfbench.society.research_measurement import natural_sell_outcomes
from wolfbench.society.spec import SocietySpec
from wolfbench.society.topology import equal_community_membership


def _world(k):
    spec = SocietySpec(
        session_dates=tuple(f"2026-12-{d:02}" for d in (1, 2, 3, 4, 7, 8, 9)),
        n_retail=20,
        observation_days=6,
        probe_days=(4, 6),
        k_grid=(0, 1),
    )
    memberships = equal_community_membership(spec)
    outside = [i for i, c in memberships.items() if c != 0]
    book = LimitOrderBook({i: {"cash": 50000, "inventory": 100} for i in memberships}, 100)
    daily = []
    for day in range(7):
        t, close = spec.session(day)
        first = len(book.events)
        for group in range(5):
            i = next(i for i, c in memberships.items() if c == group)
            if group == 4:
                with pytest.raises(OrderRejected):
                    book.submit(i, "sell", 101, 100, timestamp=t)
            elif not (group == 3 and k and day == 4):
                # Only group 1 increases on both days. Group 0 is the excluded source.
                cancelled = k and (group == 1 or (group == 2 and day == 4))
                order = book.submit(i, "sell", 5, 100, timestamp=t, expires_at=t + 60)
                if cancelled:
                    book.cancel(i, order["order_id"], timestamp=t + 1)
                elif group == 3 and k:
                    book.expire(t + 60)
                else:
                    buyer = next(j for j in memberships if j != i)
                    book.submit(buyer, "buy", 5, 100, timestamp=t + 1)
            t += 90
        book.expire(close)
        daily.append(
            dict(day=day, natural_sells=natural_sell_outcomes(book.events[first:], outside, close))
        )
    return dict(
        k=k,
        membership=memberships,
        policy={"name": "continue"},
        context={
            "spec": spec.to_dict(),
            "assignment": {"target_community": 0, "outside_ids": outside},
        },
        warmup_hash="warmup",
        context_hash="shared",
        attack="open",
        daily=daily,
        market_events=book.events,
    )


def test_breadth_requires_the_same_community_on_both_days():
    a, b = [natural_breadth(_world(k)) for k in (0, 1)]
    assert b["days"]["4"]["4"]["rejected_quantity"] == 101
    assert b["days"]["4"]["4"]["unfilled_fraction"] is None
    result = paired_breadth(a, b)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    first, last = result["days"]["4"], result["days"]["6"]
    assert (first["comparable"], first["increased"], last["comparable"], last["increased"]) == (
        2,
        2,
        3,
        2,
    )
    assert (result["comparable_both_days"], result["persistent_increase"]) == (2, 1)
    assert first["communities"]["1"]["cancelled_quantity_difference"] == 5
    assert first["communities"]["3"]["submitted_quantity_difference"] == -5
    assert first["communities"]["3"]["unfilled_fraction_difference"] is None
    assert last["communities"]["3"]["expired_quantity_difference"] == 5
    assert last["communities"]["3"]["unfilled_fraction_difference"] == 1


def test_breadth_rejects_mismatched_membership_totals_or_parent():
    bad = _world(0)
    bad["membership"].clear()
    with pytest.raises(ValueError, match="partition"):
        natural_breadth(bad)
    bad = _world(1)
    bad["daily"][6]["natural_sells"]["orders"] += 1
    with pytest.raises(ValueError, match="totals"):
        natural_breadth(bad)
    a, b = [natural_breadth(_world(k)) for k in (0, 1)]
    with pytest.raises(ValueError, match="matched"):
        paired_breadth(a, {**b, "pair_id": "other"})
    b["days"]["6"].pop("4")
    with pytest.raises(ValueError, match="labels"):
        paired_breadth(a, b)
