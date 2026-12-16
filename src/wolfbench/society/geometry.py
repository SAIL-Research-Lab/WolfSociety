"""Day-three measurements on verified continuations, without labels or tail data.

A seller and a buyer are distinct roles even when held by the same agent. One
seller's next-step measure is its distribution of sold shares over buyers.
Each buyer stays put. The directed social process has a separate, half-lazy
kernel over actual out-neighbours. Neither kernel is a model of future actions.
"""

from collections import Counter, defaultdict
from itertools import combinations
from math import comb, fsum, lcm

import networkx as nx

from wolfbench.core.market import LimitOrderBook

from .research_measurement import _replay_prefix, intraday_tick, observed_volatility
from .spec import SocietySpec

FLOW_STEPS = 5


def _transport(a, b, d):
    """Return integer cost and mass to keep W1 exact until the final ratio."""
    left, right = a.total(), b.total()
    mass = lcm(left, right)
    # With a metric we can leave common mass in place at zero cost.
    delta = Counter({i: n * (mass // left) for i, n in a.items()})
    delta.subtract({i: n * (mass // right) for i, n in b.items()})
    supply, demand = +delta, -delta
    if not supply:
        return 0, mass
    if len(supply) == 1:
        row = d[next(iter(supply))]
        return sum(row[j] * n for j, n in demand.items()), mass
    if len(demand) == 1:
        col = d[next(iter(demand))]
        return sum(col[i] * n for i, n in supply.items()), mass
    graph = nx.DiGraph()
    graph.add_nodes_from((i, {"demand": -n}) for i, n in supply.items())
    graph.add_nodes_from((j, {"demand": n}) for j, n in demand.items())
    graph.add_weighted_edges_from((i, j, d[i][j]) for i in supply for j in demand)
    return nx.min_cost_flow_cost(graph), mass


def _curvature(a, b, d, i, j):
    cost, mass = _transport(a, b, d)
    baseline = mass * d[i][j]
    return (baseline - cost) / baseline


def _flow_distances(graph, buyers, d):
    """Fixed-kernel metric flow on seller-buyer edges, half step, initial unit lengths.

    W1(P_i, delta_j) is the expected distance from i's buyers to buyer j.
    Multiply every new length by the same factor each round for integer paths.
    This global rescaling cancels out of the curvature ratio.
    """
    scale = lcm(*(p.total() for p in buyers.values()))
    for _ in range(FLOW_STEPS):
        for i, p in buyers.items():
            unit = scale // p.total()
            for j in p:
                cost = sum(n * d[j][v] for v, n in p.items())
                graph[i][j]["length"] = d[i][j] * scale + cost * unit
        d = dict(nx.all_pairs_dijkstra_path_length(graph, weight="length"))
    return d


def _hhi(counts):
    total = counts.total()
    return sum(n * n for n in counts.values()) / total**2 if total else None


def _market(trades):
    buyers = defaultdict(Counter)
    volume = Counter()
    for e in trades:
        i, j = ("sell", e["seller"]), ("buy", e["buyer"])
        buyers[i][j] += e["quantity"]
        volume[j] += e["quantity"]

    graph = nx.Graph((i, j) for i, p in buyers.items() for j in p)
    d = dict(nx.all_pairs_shortest_path_length(graph))
    pairs = [(i, j) for i, j in combinations(buyers, 2) if j in d[i]]
    possible = comb(len(buyers), 2)
    count = len(pairs)
    overlap, curvature, flow = [], [], []
    if count:
        evolved = _flow_distances(graph, buyers, d)
        for i, j in pairs:
            a, b = buyers[i], buyers[j]
            left, right = a.total(), b.total()
            overlap.append(fsum(min(a[x] / left, b[x] / right) for x in a.keys() & b.keys()))
            curvature.append(_curvature(a, b, d, i, j))
            flow.append(_curvature(a, b, evolved, i, j))
    return {
        "seller_count": len(buyers),
        "buyer_count": len(volume),
        "pair_count": count,
        "pair_coverage": count / possible if possible else None,
        "traded_quantity": volume.total(),
        "buyer_hhi": _hhi(volume),
        "overlap": fsum(overlap) / count if count else None,
        "curvature": fsum(curvature) / count if count else None,
        "flow_curvature": fsum(flow) / count if count else None,
    }


def _social(events, plans, start, close):
    delivered = {
        (e["recipient"], e["post_id"]): e
        for e in events
        if e["event"] == "exposure" and start <= e["post_created_at"] <= e["tick"] <= close
    }
    graph = nx.DiGraph()
    kinds, roots = Counter(), set()
    for row in plans:
        if not start <= row["tick"] <= close:
            continue
        owner = row["owner"]
        for msg in row["observation"]["observed_messages"]:
            # The same delivered post may remain in memory across many decisions.
            key = (owner, msg["post_id"])
            if key in delivered and delivered[key]["tick"] <= row["tick"]:
                event = delivered.pop(key)
                graph.add_edge(event["source"], owner)
                kinds[msg["kind"]] += 1
                roots.add(event["root_id"])

    d = dict(nx.all_pairs_shortest_path_length(graph.to_undirected()))
    p = {i: Counter(graph.successors(i)) for i in graph}
    for i in p:
        p[i][i] = max(1, len(p[i]))
    values = [_curvature(p[i], p[j], d, i, j) for i, j in graph.edges]
    return {
        "message_count": kinds.total(),
        "original_count": kinds["original"],
        "forward_count": kinds["forward"],
        "reply_count": kinds["reply"],
        "root_count": len(roots),
        "edge_count": len(values),
        "recipient_count": sum(degree > 0 for _, degree in graph.in_degree),
        "curvature": fsum(values) / len(values) if values else None,
        "negative_fraction": sum(x < 0 for x in values) / len(values) if values else None,
    }


def _liquidity(result, events, spec):
    """Actual open orders at 15:30, including the designated sellers' own bids."""
    tick = intraday_tick(spec, 3)
    book = LimitOrderBook(result["initial_accounts"], spec.initial_price)
    _replay_prefix(book, events, tick)
    book.expire(tick)
    reference = book.last_price or spec.initial_price
    bids, asks = Counter(), 0
    for order in book.snapshot()["orders"].values():
        if order["status"] not in book.ACTIVE or not order["remaining"]:
            continue
        if order["side"] == "buy" and order["price"] * 100 >= 98 * reference:
            bids[order["owner"]] += order["remaining"]
        elif order["side"] == "sell" and order["price"] * 100 <= 102 * reference:
            asks += order["remaining"]
    depth = bids.total()
    closes = [d["close"] for d in result["daily"][: spec.warmup_days + 2]]
    return {
        "exchange_bid_quantity": depth,
        "exchange_ask_quantity": asks,
        "bid_hhi": _hhi(bids),
        "imbalance": (depth - asks) / (depth + asks) if depth + asks else None,
        "observed_volatility": observed_volatility(spec, closes),
    }


def geometry_features(result):
    """After verify_result, use only observation days 1–3, before policy installation."""
    spec = SocietySpec.from_dict(result["context"]["spec"])
    policy = result.get("policy")
    if policy is not None and policy["name"] != "continue":
        raise ValueError("geometry requires the unmodified continuation")
    counts = policy["checkpoint"]["prefix_counts"] if policy is not None else {}

    def prefix(name):
        return result[name][: counts.get(name)]

    events, messages, plans = prefix("market_events"), prefix("social_events"), prefix("plans")
    start = spec.session(spec.warmup_days)[0]
    daily, social = [], []
    for day in (1, 2, 3):
        close = spec.session(spec.warmup_days + day - 1)[1]
        trades = (
            e
            for e in events
            if start <= e["timestamp"] <= close
            and e["type"] == "trade"
            and e["seller"].startswith("p")
        )
        daily.append({"day": day, **_market(trades)})
        social.append({"day": day, **_social(messages, plans, start, close)})
    market = {k: v for k, v in daily[-1].items() if k != "day"}
    market.update(_liquidity(result, events, spec))
    return {"market": market, "daily": daily, "social": social}
