"""Analytic transport examples and leakage guards for prefix measurements."""

import json
from collections import Counter
from copy import deepcopy
from itertools import permutations
from pathlib import Path

import networkx as nx
import pytest
from test_research_allocation import study_spec

from wolfbench.artifacts import canonical_hash, read_json
from wolfbench.core.market import LimitOrderBook
from wolfbench.society.design import validate_bundle
from wolfbench.society.geometry import _market, _social, _transport, geometry_features
from wolfbench.society.market import initial_accounts
from wolfbench.society.matrix import CALIBRATION, campaign_plan, research_bundle, select_groups
from wolfbench.society.policy_allocation import _candidate
from wolfbench.society.research_measurement import intraday_tick, observed_volatility
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.validation import verify_result


def test_integer_transport_matches_exhaustive_assignment_with_shared_mass():
    d = dict(nx.all_pairs_shortest_path_length(nx.path_graph(7)))
    # Expand 3 and 2 units of observations to 6 atoms in each measure.
    a, b = [0, 3, 6], [1, 4]
    expected = min(
        sum(d[x][y] for x, y in zip(a * 2, order, strict=True)) for order in permutations(b * 3)
    )
    assert _transport(Counter(a), Counter(b), d) == (expected, 6)
    # Shared mass is cancelled at zero cost, leaving two suppliers and two demands.
    assert _transport(Counter([0, 1, 3]), Counter([2, 3, 6]), d) == (7, 3)


def test_unequal_seller_distributions_have_hand_computable_ricci_flow():
    # Two sellers share buyer B. The first sells 1:3 to A:B, the second
    # 1:1 to B:C. A and the second seller are the same person's distinct roles.
    trades = [
        dict(seller="x", buyer="y", quantity=1),
        dict(seller="x", buyer="b", quantity=3),
        dict(seller="y", buyer="b", quantity=2),
        dict(seller="y", buyer="c", quantity=2),
    ]
    m = _market(trades)
    assert m["traded_quantity"] == 8 and m["pair_coverage"] == 1
    assert m["buyer_hhi"] == 30 / 64
    assert m["overlap"] == 0.5
    # W1=1.5, d(x,y)=2. Each seller's two lengths still sum to 2 under flow.
    # l(x,B) halves its displacement from 1/2 each round, l(y,B)=1.
    # Thus d5(x,y)=97/64, W1=96/64.
    assert m["curvature"] == 0.25
    assert m["flow_curvature"] == pytest.approx(1 / 97)
    # Multiplying volumes changes the market's absolute scale, not its geometry.
    scaled = _market([dict(t, quantity=10 * t["quantity"]) for t in reversed(trades)])
    assert scaled == dict(m, traded_quantity=80)


def test_incomparable_sellers_are_not_zero_curvature():
    a = dict(seller="a", buyer="b", quantity=1)
    b = dict(seller="b", buyer="a", quantity=1)
    for trades, coverage in (([], None), ([a], None), ([a, b], 0)):
        m = _market(trades)
        assert m["pair_count"] == 0 and m["pair_coverage"] == coverage
        assert m["curvature"] is m["flow_curvature"] is m["overlap"] is None
    m = _market([a, b, dict(a, seller="c")])
    assert m["pair_count"] == 1 and m["pair_coverage"] == 1 / 3
    assert m["curvature"] == m["flow_curvature"] == m["overlap"] == 1


def test_half_lazy_kernel_uses_only_first_actual_plan_after_delivery():
    def delivery(source, recipient, pid, tick):
        return dict(
            event="exposure",
            source=source,
            recipient=recipient,
            root_id="o",
            post_id=pid,
            tick=tick,
            post_created_at=tick - 1,
        )

    def plan(owner, tick, pid, kind):
        return dict(
            owner=owner,
            tick=tick,
            observation={"observed_messages": [dict(post_id=pid, kind=kind)]},
        )

    messages = [
        delivery("w", "a", "old", 1),
        delivery("a", "b", "o", 2),
        delivery("b", "c", "f", 5),
        delivery("c", "b", "r", 7),
    ]
    plans = [
        plan("a", 2, "old", "original"),
        plan("b", 2, "o", "original"),
        plan("c", 4, "f", "forward"),
        plan("b", 5, "o", "original"),
        plan("c", 6, "f", "forward"),
        plan("b", 8, "r", "reply"),
    ]
    none = _social(messages, [], 1, 7)
    assert none["curvature"] is none["negative_fraction"] is None
    assert none["message_count"] == 0
    assert _social(messages, plans, 1, 5)["message_count"] == 1
    at7 = _social(messages, plans, 1, 7)
    # A->B->C has directed curvatures 0 and 1/2. C has no outgoing edge.
    assert at7["curvature"] == 0.25 and at7["negative_fraction"] == 0
    assert at7["message_count"] == at7["edge_count"] == 2
    assert at7["original_count"] == at7["forward_count"] == at7["root_count"] == 1
    assert at7["reply_count"] == 0 and _social(messages, plans, 1, 8)["reply_count"] == 1


@pytest.mark.parametrize("same_second", [False, True])
def test_real_book_expiry_depth_and_same_second_updates(same_second):
    s = study_spec()
    tick = intraday_tick(s, 3)
    accounts = initial_accounts(s)
    book = LimitOrderBook(accounts, s.initial_price)
    book.submit("p000001", "buy", 10, 9800, timestamp=tick - 7, expires_at=tick)
    book.submit("p000002", "buy", 7, 9799, timestamp=tick - 6)
    book.submit("p000003", "sell", 5, 10200, timestamp=tick - 5)
    book.submit("p000004", "sell", 8, 10201, timestamp=tick - 4)
    book.submit("p000005", "buy", 2, 9800, timestamp=tick - 3)
    book.submit("p000005", "buy", 1, 9900, timestamp=tick - 2)
    if same_second:
        book.submit("p000006", "buy", 9, 9900, timestamp=tick)
        order = book.submit("p000007", "buy", 11, 9900, timestamp=tick)
        book.cancel("p000007", order["order_id"], timestamp=tick)
    book.submit("p000008", "buy", 10, 9900, timestamp=tick + 1)
    book.expire(s.session(3)[1])
    closes = [10200, 10200, 10000, 9999]
    counts = dict(market_events=len(book.events), plans=0, social_events=0)
    result = {
        "context": {"spec": s.to_dict()},
        "initial_accounts": accounts,
        "market_events": book.events,
        "plans": [],
        "social_events": [],
        "daily": [{"close": v} for v in closes],
        "policy": {
            "name": "continue",
            "family": "support",
            "checkpoint": {
                "prefix_counts": counts,
                "state": {"book": book.snapshot(), "closes": closes},
                "hash": "fixture",
            },
        },
        "k": 0,
    }
    m = geometry_features(result)["market"]
    baseline = _candidate(
        {"policy_doses": [0, 1], "seed": s.seed, "retail": 20, "capacity": 1}, result
    )
    depth = 12 if same_second else 3
    assert m["exchange_bid_quantity"] == baseline["features"]["exchange_bid_quantity"] == depth
    assert m["exchange_ask_quantity"] == 5
    assert m["imbalance"] == (depth - 5) / (depth + 5)
    assert m["bid_hhi"] == (10 / 16 if same_second else 1.0)
    assert m["observed_volatility"] == observed_volatility(s, closes[:-1])
    assert m["seller_count"] == 0 and m["buyer_hhi"] is None


def test_full_calibration_prefix_ignores_hidden_assignment_and_policy_tail():
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    (g,) = select_groups(
        campaign_plan(source), CALIBRATION, route="blocked", seed=101, capacity=0.5
    )
    b = research_bundle(source, g)
    s = validate_bundle(b)
    f = build_topologies(s, b["network_profile"], b["topology_protocol"], baseline_only=True)
    w = SocietyWorld(
        s,
        f,
        mechanism=g["mechanism"],
        behaviour_model=b["behaviour_model"],
        decision_protocol=g["decision_protocol"],
    ).warmup()
    _, r = next(w.policy_branches(0))
    verify_result(r)
    before = canonical_hash(r)
    features = geometry_features(r)
    assert before == canonical_hash(r)
    assert features == json.loads(json.dumps(features, allow_nan=False))
    assert features["market"]["pair_count"] > 0
    for day, (market, social) in enumerate(
        zip(features["daily"], features["social"], strict=True), 1
    ):
        assert market["day"] == social["day"] == day
        assert market["traded_quantity"] == sum(
            e["quantity"]
            for e in r["market_events"]
            if e["type"] == "trade"
            and e["seller"].startswith("p")
            and s.session(1)[0] <= e["timestamp"] <= s.session(day)[1]
        )
        assert social["message_count"] >= social["edge_count"] > 0
    assert all(features["market"][k] == v for k, v in features["daily"][-1].items() if k != "day")
    # A subsequent outcome, label, and hidden cohort cannot alter any feature.
    changed = deepcopy(r)
    changed.update(k=1, harmful_ids=["x"], probes=[], final_snapshot={})
    changed["context"]["assignment"] = {}
    changed["daily"][4]["close"] = 1
    changed["market_events"].append(
        dict(timestamp=s.session(4)[1], type="trade", buyer="x", seller="p000010", quantity=500000)
    )
    assert geometry_features(changed) == features
    changed["policy"]["name"] = "stop"
    with pytest.raises(ValueError, match="continuation"):
        geometry_features(changed)
    del changed["policy"]
    assert geometry_features(changed) == features
