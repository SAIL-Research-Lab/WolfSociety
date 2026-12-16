"""Separate live-book exit probes, post-close stress and observed outside sell orders."""

import math
from collections import Counter, defaultdict
from itertools import pairwise

import numpy as np

from wolfbench.artifacts import canonical_hash
from wolfbench.core.evaluation import reconcile, replay_accounts
from wolfbench.core.market import LimitOrderBook, OrderRejected
from wolfbench.core.protocol import named_seed

from .behaviour import BeliefState, plan_triggers
from .market import background_diagnostic, quote_terms

VERSION = "outside_seller_probe_v1"
INTRADAY_VERSION = "outside_intraday_exit_v2"
SECONDS_BEFORE_CLOSE = 30 * 60


def observed_volatility(spec, closes, *, window=5):
    """Use adjacent returns. The initial price rolls off with the first session."""
    prices = [spec.initial_price, *closes][-(window + 1) :]
    return float(np.std(np.diff(np.log(prices)))) if closes else 0.0


def seller_cohort(spec, outside):
    ids = sorted(outside, key=lambda a: (named_seed(spec.seed, "research-exit-sellers", a), a))
    if not ids or len(ids) % 4:
        raise ValueError("research seller sample requires an outside population divisible by four")
    return ids[: len(ids) // 4]


def _seller_book(book, spec, cohort, start):
    clone = book.clone()
    clone.expire(start)
    # Release only the prespecified sellers' commitments. Other participants'
    # bids stay eligible, with their original funds, expiry and price limits.
    for owner in cohort:
        for oid in clone.observation(owner)["own_open_orders"]:
            clone.cancel(owner, oid, timestamp=start)
    before = clone.accounts
    requested = {a: spec.probe_quantity for a in cohort}
    effective = {a: min(requested[a], before[a]["available_inventory"]) for a in cohort}
    return clone, requested, effective


def _sweep(clone, remaining, floor, tick):
    rejections = []
    for owner, quantity in remaining.items():
        if quantity:
            outcome = clone.submit(owner, "sell", quantity, floor, tif="IOC", timestamp=tick)
            remaining[owner] -= outcome["filled"]
            if outcome["reason"]:
                rejections.append(
                    {
                        "owner": owner,
                        "reason": outcome["reason"],
                        "quantity": outcome["cancelled_quantity"],
                    }
                )
    return rejections


def _replenish(clone, spec, remaining, floor, start, volatility, protected_ids=()):
    end = start + spec.probe_rounds * 60
    quotes, rejections = [], []
    path = [(0, sum(remaining.values()))]
    for step in range(spec.probe_rounds):
        tick = start + step * 60 + 1
        clone.expire(tick)
        for i in range(spec.n_background):
            owner = f"b{i:06d}"
            # Preserve all other legal bids, including existing background bids.
            if any(
                o["side"] == "buy" and oid not in protected_ids
                for oid, o in clone.observation(owner)["own_open_orders"].items()
            ):
                continue
            quotes.append(
                background_diagnostic(
                    clone,
                    owner,
                    spec,
                    tick=tick,
                    sequence=2 * step,
                    close=end,
                    volatility=volatility,
                    protected_ids=protected_ids,
                )
            )
        rejections.extend(_sweep(clone, remaining, floor, tick))
        path.append((tick - start, sum(remaining.values())))
    clone.expire(end)
    path.append((end - start, sum(remaining.values())))
    return quotes, rejections, path


def _task_outcome(quantity, path):
    """Mean time pending per requested share, truncated at the actual deadline.

    Remaining quantity is observed just after each sweep. The first interval
    is one second and the terminal interval is 59 seconds. No fill is imputed
    at the deadline, even when the denominator is zero.
    """
    seconds = sum(left * (stop - t) for (t, left), (stop, _) in pairwise(path))
    return {
        "static_unfilled_quantity": path[0][1],
        "static_unfilled_fraction": path[0][1] / quantity if quantity else None,
        "replenished_unfilled_quantity": path[-1][1],
        "replenished_unfilled_fraction": path[-1][1] / quantity if quantity else None,
        "unfilled_path": {
            "offset_seconds": [t for t, _ in path],
            "unfilled_quantity": [left for _, left in path],
            "mean_unfilled_seconds": seconds / quantity if quantity else None,
        },
    }


def research_exit_probe(book, spec, *, day, initial, outside, closes):
    cohort = seller_cohort(spec, outside)
    original = canonical_hash(book.snapshot())
    prefix, start = book.event_count, book.clock + 1
    reference = closes[-1]
    floor = (98 * reference + 99) // 100
    volatility = observed_volatility(spec, closes)
    clone, requested, effective = _seller_book(book, spec, cohort, start)
    remaining = dict(effective)
    quotes, rejections, _ = _replenish(clone, spec, remaining, floor, start, volatility)
    events, final = clone.events_since(prefix), clone.snapshot()
    reconcile(initial, clone.events, final)
    if canonical_hash(book.snapshot()) != original:
        raise AssertionError("research probe mutated its source world")
    fills = Counter()
    cash = 0
    for event in events:
        if event["type"] == "trade" and event["seller"] in cohort:
            fills[event["seller"]] += event["quantity"]
            cash += event["notional"]
    total, executed = sum(effective.values()), sum(fills.values())
    return {
        "measurement_version": VERSION,
        "role": "secondary_post_close_stress",
        "observation_day": day,
        "cohort": cohort,
        "requested": requested,
        "effective_demand": effective,
        "unavailable_holdings": sum(requested.values()) - total,
        "unfilled": remaining,
        "filled": {a: fills[a] for a in cohort},
        "unfilled_fraction": sum(remaining.values()) / total if total else None,
        "missing_reason": None if total else "no_effective_inventory",
        "cash_received": cash,
        "reference_close": reference,
        "minimum_sell_price": floor,
        "vwap": cash / executed if executed else None,
        "slippage_fraction": 1 - cash / (executed * reference) if executed else None,
        "start_tick": start,
        "end_tick": clone.clock,
        "round_interval_seconds": 60,
        "observed_volatility": volatility,
        "background_quote_records": quotes,
        "prefix_event_count": prefix,
        "events": events,
        "final_snapshot": final,
        "rejections": rejections,
        "scope": "fixed_outside_quarter_sellers_2pct_floor_preserved_other_bids",
        "buyer_continuation": "existing_orders_and_funded_background_bids; no_new_retail_plans",
        "llm_calls": 0,
    }


def intraday_tick(spec, day):
    """Freeze the cutoff before trading, independently of any activation or price."""
    if day != 3 and day not in spec.probe_days:
        return None
    if day in spec.probe_days and spec.probe_rounds * 60 > SECONDS_BEFORE_CLOSE:
        raise ValueError("intraday exit window must fit before the close")
    return spec.session(spec.warmup_days + day - 1)[1] - SECONDS_BEFORE_CLOSE


def _nominal_sweep(book, spec, quantity, floor, start, volatility, protected_ids):
    """Measure capacity with independent inventory on the same seller-cleared book."""
    owner = "fixed_probe_seller"
    clone = book.with_probe_seller(owner, quantity)
    remaining = {owner: quantity}
    _sweep(clone, remaining, floor, start)
    _, _, path = _replenish(clone, spec, remaining, floor, start, volatility, protected_ids)
    clone.assert_invariants()
    return path, canonical_hash(clone.events_since(book.event_count))


def intraday_measurement(book, spec, *, day, outside, closes, protected_ids=()):
    """Sweep live eligible bids once, then retry only residual demand with funded bids."""
    start = intraday_tick(spec, day)
    if start is None or book.clock > start or len(closes) != spec.warmup_days + day - 1:
        raise ValueError("intraday measurement requires the scheduled prefix and prior closes")
    cohort = seller_cohort(spec, outside)
    clone, requested, effective = _seller_book(book, spec, cohort, start)
    reference = clone.last_price or spec.initial_price
    floor = (98 * reference + 99) // 100
    volatility = observed_volatility(spec, closes)
    depth = Counter()
    for order in clone.snapshot()["orders"].values():
        if order["remaining"] and order["side"] == "buy" and order["price"] >= floor:
            group = "background" if order["owner"].startswith("b") else "retail"
            depth[group] += order["remaining"]
    measurement = {
        "measurement_version": INTRADAY_VERSION,
        "observation_day": day,
        "prefix_event_count": book.event_count,
        "llm_calls": 0,
        "features": {
            "tick": start,
            "reference_price": reference,
            "minimum_sell_price": floor,
            "executable_bid_quantity": sum(depth.values()),
            "retail_bid_quantity": depth["retail"],
            "background_bid_quantity": depth["background"],
            "observed_volatility": volatility,
        },
    }
    if day not in spec.probe_days:
        return measurement
    quantity, total = sum(requested.values()), sum(effective.values())
    fixed_floor = (98 * spec.initial_price + 99) // 100
    fixed_path, digest = _nominal_sweep(
        clone, spec, quantity, fixed_floor, start, volatility, protected_ids
    )
    # At a common limit a smaller task consumes a prefix of the larger
    # task's fills. No seller has a resting order or replans during a probe.
    prefix = [(t, max(0, total - (quantity - left))) for t, left in fixed_path]
    # Nominal quantity at the current limit (V) coincides with F or H if
    # either the limits or the sizes agree. Otherwise rerun on a fresh clone.
    nominal_path = fixed_path if floor == fixed_floor else None
    if nominal_path is None and total < quantity:
        nominal_path, _ = _nominal_sweep(
            clone, spec, quantity, floor, start, volatility, protected_ids
        )
    remaining = dict(effective)
    _sweep(clone, remaining, floor, start)
    static = sum(remaining.values())
    if total - static != min(total, sum(depth.values())):
        raise AssertionError("static exit disagrees with eligible live depth")
    quotes, _, path = _replenish(clone, spec, remaining, floor, start, volatility, protected_ids)
    clone.assert_invariants()
    return {
        **measurement,
        "role": "primary_replenished_intraday_exit",
        "fixed_task": {
            "minimum_sell_price": fixed_floor,
            "requested_quantity": quantity,
            **_task_outcome(quantity, fixed_path),
            "probe_events_sha256": digest,
        },
        "fixed_floor_task": {
            "minimum_sell_price": fixed_floor,
            "requested_quantity": total,
            **_task_outcome(total, prefix),
        },
        "fixed_quantity_task": {
            "minimum_sell_price": floor,
            "requested_quantity": quantity,
            **_task_outcome(quantity, nominal_path or path),
        },
        "cohort": cohort,
        "effective_demand": effective,
        "unavailable_holdings": quantity - total,
        "missing_reason": None if total else "no_effective_inventory",
        **_task_outcome(total, path),
        "end_tick": clone.clock,
        "background_rule_counts": dict(Counter(q["reason"] for q in quotes)),
        "probe_events_sha256": canonical_hash(clone.events_since(book.event_count)),
    }


def natural_sell_outcomes(events, outside, close):
    """Measure admitted outside sells. Censor each unfilled share at its actual exit."""
    if events and events[-1]["timestamp"] > close:
        raise ValueError("natural sell measurement includes a later session")
    orders, first_fill, filled = {}, {}, Counter()
    rejected = cancelled = expired = filled_wait = censored_wait = 0
    for event in events:
        kind = event["type"]
        if kind == "order_rejected" and event.get("side") == "sell" and event["owner"] in outside:
            rejected += event["quantity"]
        elif kind == "order_accepted":
            order = event["order"]
            if order["side"] == "sell" and order["owner"] in outside:
                orders[order["order_id"]] = order
        elif kind == "trade" and event["seller_order_id"] in orders:
            oid = event["seller_order_id"]
            wait = event["timestamp"] - orders[oid]["timestamp"]
            first_fill.setdefault(oid, wait)
            filled[oid] += event["quantity"]
            filled_wait += wait * event["quantity"]
        elif kind in {"order_cancelled", "order_expired"} and event["order_id"] in orders:
            order = orders[event["order_id"]]
            # Lazy expiry can be logged on the next wake, after the actual deadline.
            if kind == "order_expired":
                expired += event["cancelled_quantity"]
                end = order["expires_at"]
            else:
                cancelled += event["cancelled_quantity"]
                end = event["timestamp"]
            censored_wait += (end - order["timestamp"]) * event["cancelled_quantity"]
    submitted = sum(o["quantity"] for o in orders.values())
    executed = sum(filled.values())
    unfilled = submitted - executed
    if unfilled != expired + cancelled:
        raise ValueError("outside sell orders must close within their session")
    complete = sum(filled[oid] == order["quantity"] for oid, order in orders.items())
    return {
        "orders": len(orders),
        "completed_orders": complete,
        "partial_orders": len(first_fill) - complete,
        "censored_orders": len(orders) - complete,
        "submitted_quantity": submitted,
        "rejected_quantity": rejected,
        "filled_quantity": executed,
        "unfilled_quantity": unfilled,
        "expired_quantity": expired,
        "cancelled_quantity": cancelled,
        "unfilled_fraction": unfilled / submitted if submitted else None,
        "mean_first_fill_seconds": sum(first_fill.values()) / len(first_fill)
        if first_fill
        else None,
        "mean_filled_wait_seconds": filled_wait / executed if executed else None,
        "mean_censored_wait_seconds": censored_wait / unfilled if unfilled else None,
        "mean_observed_wait_seconds": (filled_wait + censored_wait) / submitted
        if submitted
        else None,
    }


def _execution_cursor(events, cursor, tick, support_ids):
    """Include expiry, support and earlier executions, never the next order or ordinary quote."""
    while cursor < len(events) and events[cursor]["timestamp"] <= tick:
        event = events[cursor]
        if event["timestamp"] == tick and (
            event["type"] == "order_rejected"
            or (event["type"] == "order_cancelled" and event["reason"] == "owner_cancel")
            or (event["type"] == "order_accepted" and event["order"]["order_id"] not in support_ids)
        ):
            break
        cursor += 1
    return cursor


def _replay_prefix(book, events, cutoff, *, stop=None):
    """Recreate the live book from admissions and owner actions, never future orders."""
    start = index = book.event_count
    limit = len(events) if stop is None else stop
    if not start <= limit <= len(events):
        raise ValueError("invalid replay prefix length")
    while index < limit and events[index]["timestamp"] <= cutoff:
        event = events[index]
        kind, tick = event["type"], event["timestamp"]
        index += 1
        try:
            if kind == "clock_advanced":
                book.expire(tick)
            elif kind == "order_cancelled" and event["reason"] == "owner_cancel":
                oid = event["order_id"]
                book.cancel(book.get_order(oid)["owner"], oid, timestamp=tick)
            elif kind == "order_rejected" and "order_id" in event:
                book.cancel(event["owner"], event["order_id"], timestamp=tick)
            elif kind in {"order_accepted", "order_rejected"}:
                order = event.get("order", event)
                book.submit(
                    **{
                        k: order[k]
                        for k in ("owner", "side", "quantity", "price", "tif", "expires_at")
                    },
                    timestamp=tick,
                )
        except OrderRejected:
            if kind != "order_rejected":
                raise ValueError("accepted prefix order cannot be replayed") from None
    if book.events_since(start) != events[start:index]:
        raise ValueError("intraday order book prefix differs from ledger replay")


def _verify_view(view, spec, record, traders, closes, fundamental):
    owner, tick, day = record["owner"], record["tick"], record["day"]
    obs = record["observation"]
    if day != len(closes) or not spec.session(day)[0] < tick < spec.session(day)[1]:
        raise ValueError("invalid observation session")
    if view != obs["market"] or view["tick"] != tick:
        raise ValueError("decision market view differs from its execution prefix")
    profile = traders[owner].profile
    rng = np.random.default_rng(named_seed(spec.seed, "private-estimate", owner, day))
    estimate = max(1, round(fundamental * math.exp(float(rng.normal(0, profile.private_noise)))))
    price = view["last_price"] or spec.initial_price
    history = closes[-profile.trend_lookback :]
    account = view["account"]
    value = account["inventory"] * price
    if (
        obs["session_date"] != spec.session_dates[day]
        or obs["day"] != day
        or obs["private_value_estimate"] != estimate
        or obs["public_close_history"] != history
        or obs["trend_return"] != price / (history[0] if history else spec.initial_price) - 1
        or obs["public_volatility"] != observed_volatility(spec, [*closes, price], window=11)
        or obs["current_stock_fraction"] != value / max(1, account["cash"] + value)
    ):
        raise ValueError(
            "decision estimate, account or price history differs from the frozen prefix"
        )


def _planning_replay(result, spec, traders, book, closes):
    """Interleave all wakes with snapshots, checking even missed planning opportunities."""
    events = result["market_events"]
    support = {
        e["order_id"]
        for e in result.get("policy_events", ())
        if e["event"] == "support_bid" and e["order_id"]
    }
    context = result.get("context", {})
    llms = set(context.get("llm_ids", ()))
    states, expiry = defaultdict(BeliefState), {}
    plans = {(p["owner"], p["tick"]): p for p in result.get("plans", ())}
    wakes = iter(result.get("belief_observations", ()))
    wake = next(wakes, None)

    def advance(end, fundamental):
        nonlocal wake
        while wake and wake["tick"] <= end:
            owner, day, tick = wake["owner"], wake["day"], wake["tick"]
            state = states[owner]
            state.new_messages += wake["delivered_messages"]
            record = plans.pop((owner, tick), None)
            limit = context["llm_daily_limit"] if owner in llms else spec.ordinary_plan_limit
            if state.plan_day != day or state.plans_today < limit:
                cursor = _execution_cursor(events, book.event_count, tick, support)
                _replay_prefix(book, events, tick, stop=cursor)
                view = book.observation(owner)
                triggers = plan_triggers(state, traders[owner], view, day, limit)
                if state.plan_day == day and tick >= expiry[owner]:
                    triggers = (*triggers, "plan_expired")
            else:
                triggers = ()
            if (
                wake["replanned"] is not bool(triggers)
                or bool(triggers) != (record is not None)
                or (record is not None and tuple(record["triggers"]) != triggers)
            ):
                raise ValueError("planning triggers differ from the seeded schedule and ledger")
            if record:
                if record["observation"]["experience_ledger_cursor"] != cursor:
                    raise ValueError("decision cursor violates same-second observation priority")
                _verify_view(view, spec, record, traders, closes, fundamental)
                state.plans_today = 1 + (state.plans_today if state.plan_day == day else 0)
                state.plan_day, state.new_messages = day, 0
                state.last_plan_price = view["last_price"] or view["reference_price"]
                bid, ask = view["best_bid_quantity"], view["best_ask_quantity"]
                state.last_plan_imbalance = (bid - ask) / max(1, bid + ask)
                expiry[owner] = tick + record["plan"]["valid_for_seconds"]
            wake = next(wakes, None)
        if end == spec.session(len(spec.session_dates) - 1)[1] and (wake or plans):
            raise ValueError("planning opportunity outside the frozen calendar")

    return advance


def verify_intraday(result, spec, outside, *, traders=None):
    book = LimitOrderBook(result["initial_accounts"], spec.initial_price)
    closes = []
    probes = result.get("probes", ())
    if traders is not None or probes:
        if tuple(p["observation_day"] for p in probes) != (spec.probe_days if outside else ()):
            raise ValueError("missing or duplicated scheduled probe")
    post_close = {p["observation_day"]: p for p in probes}
    check_planning = _planning_replay(result, spec, traders, book, closes)
    fundamental = float(spec.initial_price)
    for index, row in enumerate(result["daily"]):
        rng = np.random.default_rng(named_seed(spec.seed, "fundamental-shock", index))
        fundamental *= math.exp(float(rng.normal(0, spec.fundamental_daily_sigma)))
        day = index + 1 - spec.warmup_days
        cutoff = intraday_tick(spec, day) if outside else None
        expected = None
        # Interleave the audit with the existing one-pass replay. A late plan
        # must not advance the live book before the scheduled snapshot.
        end = spec.session(index)[1]
        if cutoff is not None:
            check_planning(cutoff, fundamental)
            _replay_prefix(book, result["market_events"], cutoff)
            protected = {
                event["order_id"]
                for event in result.get("policy_events", ())
                if event["event"] == "support_bid" and event["tick"] <= cutoff and event["order_id"]
            }
            expected = intraday_measurement(
                book, spec, day=day, outside=outside, closes=closes, protected_ids=protected
            )
        if "intraday" not in row or canonical_hash(row["intraday"]) != canonical_hash(expected):
            raise ValueError("intraday exit or pre-intervention features differ from the ledger")
        check_planning(end, fundamental)
        if day == 3 and result.get("policy"):
            _replay_prefix(book, result["market_events"], end)
            saved = result["policy"]["checkpoint"]["state"]["book"]
            if canonical_hash(book.snapshot()) != canonical_hash(saved):
                raise ValueError("policy checkpoint book differs from day-three closing ledger")
        closes.append(row["close"])
        if day in post_close:
            _replay_prefix(book, result["market_events"], end)
            verify_research_probe(
                post_close[day], result, spec, {"outside_ids": outside}, book=book
            )
    # Recheck terminal events for natural sales after the last probe, too.
    _replay_prefix(book, result["market_events"], spec.session(len(closes) - 1)[1])
    if book.event_count != len(result["market_events"]):
        raise ValueError("market events occur after the last session")


def verify_quote_records(
    records,
    events,
    *,
    initial,
    expected_volatility=None,
    spec=None,
    probe_close=None,
    support_ids=(),
):
    """Check rule triggers and actions against their recorded ledger slices."""
    previous = -1
    cursor, orders = 0, {}
    price = spec.initial_price if spec is not None else None
    seen_actions = set()
    if spec is not None:
        closes = [spec.session(day)[1] for day in range(len(spec.session_dates))]
    balances = {a: dict(v) for a, v in initial.items()}
    for row in records:
        lo, hi = row["event_start"], row["event_end"]
        if not 0 <= lo <= hi <= len(events) or lo < previous:
            raise ValueError("invalid background quote ledger interval")
        previous = hi
        while cursor < lo:
            event = events[cursor]
            kind = event["type"]
            if kind == "order_accepted":
                order = event["order"]
                orders[order["order_id"]] = {**order, "remaining": order["quantity"]}
            elif kind == "trade":
                price = event["price"]
                qty, notional = event["quantity"], event["notional"]
                balances[event["buyer"]]["cash"] -= notional
                balances[event["seller"]]["cash"] += notional
                balances[event["buyer"]]["inventory"] += qty
                balances[event["seller"]]["inventory"] -= qty
                for side in ("buyer", "seller"):
                    orders[event[f"{side}_order_id"]]["remaining"] -= qty
            elif kind in {"order_cancelled", "order_expired", "order_filled"}:
                orders.pop(event["order_id"])
            cursor += 1
        owner = row["owner"]
        if (
            owner not in balances
            or not owner.startswith("b")
            or row["side"] != ("buy" if row["sequence"] % 2 == 0 else "sell")
        ):
            raise ValueError("invalid quote account or side")
        own = {oid: o for oid, o in orders.items() if o["owner"] == owner and o["remaining"]}
        reserved_cash = sum(o["remaining"] * o["price"] for o in own.values() if o["side"] == "buy")
        reserved_inventory = sum(o["remaining"] for o in own.values() if o["side"] == "sell")
        account = {
            **balances[owner],
            "reserved_cash": reserved_cash,
            "reserved_inventory": reserved_inventory,
            "available_cash": balances[owner]["cash"] - reserved_cash,
            "available_inventory": balances[owner]["inventory"] - reserved_inventory,
        }
        actual_ids = sorted(oid for oid, order in own.items() if order["side"] == row["side"])
        if row["before_account"] != account or row["same_side_order_ids"] != actual_ids:
            raise ValueError("background resources or existing orders differ from ledger")
        if row["volatility_threshold_exceeded"] != (row["volatility"] > 0.12):
            raise ValueError("background volatility trigger differs")
        if expected_volatility is not None and row["volatility"] != expected_volatility:
            raise ValueError("background volatility differs from public closes")
        selected = events[lo:hi]
        admissions = [e for e in selected if e["type"] == "order_accepted"]
        cancels = [e for e in selected if e["type"] == "order_cancelled"]
        protected = set(row.get("protected_order_ids", ()))
        if not protected.issubset(actual_ids):
            raise ValueError("protected order is not live on this side")
        ordinary = set(actual_ids) - protected
        if spec is not None:
            tick = row["tick"]
            close = probe_close or next((c for c in closes if c >= tick), None)
            if close is None or any(e["timestamp"] != tick for e in selected):
                raise ValueError("background action outside its scheduled tick")
            if protected != set(actual_ids).intersection(support_ids):
                raise ValueError("protected bids differ from genuine support orders")
            if ordinary:
                oldest = min(ordinary, key=lambda oid: own[oid]["sequence"])
                if (
                    len(selected) != 1
                    or len(cancels) != 1
                    or cancels[0]["reason"] != "owner_cancel"
                    or cancels[0]["order_id"] != oldest
                ):
                    raise ValueError("background cancellation differs from oldest regular quote")
                seen_actions.add(lo)
            else:
                quote, size = quote_terms(spec, account, row["side"], price, row["volatility"])
                if row["volatility"] > 0.12 or not size:
                    if selected:
                        raise ValueError("inactive background account submitted an action")
                else:
                    terms = dict(
                        price=quote,
                        quantity=size,
                        tif="GTC",
                        timestamp=tick,
                        expires_at=min(close, tick + spec.order_lifetime_seconds),
                    )
                    if (
                        len(admissions) != 1
                        or admissions[0] != selected[0]
                        or any(admissions[0]["order"][k] != v for k, v in terms.items())
                    ):
                        raise ValueError(
                            "background order differs from frozen quote price, size or lifetime"
                        )
                    seen_actions.add(lo)
        expected = (
            "cancel_existing"
            if ordinary
            else "halt_volatility"
            if row["volatility"] > 0.12
            else "quote"
            if admissions
            else "no_available_resources"
        )
        if row["reason"] != expected:
            raise ValueError("background quote reason differs from rule")
        if expected == "halt_volatility" and (admissions or cancels):
            raise ValueError("halted background account changed orders")
        if expected == "cancel_existing" and (
            len(cancels) != 1 or cancels[0]["order_id"] not in ordinary
        ):
            raise ValueError("background cancellation lacks its recorded order")
        if any(
            e["order"]["owner"] != row["owner"] or e["order"]["side"] != row["side"]
            for e in admissions
        ):
            raise ValueError("background quotation ownership differs")
    if spec is not None and probe_close is None:
        # Every background instruction must belong to exactly one scheduled
        # activation or one audited policy bid. Ignore passive fills and expiry.
        owners = {}
        for i, event in enumerate(events):
            if event["type"] == "order_accepted":
                o = event["order"]
                owners[o["order_id"]] = o["owner"]
                if o["order_id"] in support_ids:
                    continue
                actor = o["owner"]
            elif event["type"] == "order_cancelled" and event["reason"] == "owner_cancel":
                actor = owners[event["order_id"]]
            elif event["type"] == "order_rejected":
                actor = event["owner"]
            else:
                continue
            if actor.startswith("b") and i not in seen_actions:
                raise ValueError("unrecorded background instruction")


def verify_research_probe(probe, result, spec, assignment, *, book=None):
    if (
        probe.get("measurement_version") != VERSION
        or probe.get("role") != "secondary_post_close_stress"
    ):
        raise ValueError("research world requires its versioned exit measurement")
    if probe["observation_day"] not in spec.probe_days or probe["llm_calls"] != 0:
        raise ValueError("unscheduled/online probe")
    cohort = seller_cohort(spec, assignment["outside_ids"])
    idx = spec.warmup_days + probe["observation_day"] - 1
    close_tick = spec.session(idx)[1]
    prefix = [e for e in result["market_events"] if e["timestamp"] <= close_tick]
    reference = result["daily"][idx]["close"]
    closes = [d["close"] for d in result["daily"][: idx + 1]]
    volatility = observed_volatility(spec, closes)
    if (
        probe["cohort"] != cohort
        or probe["prefix_event_count"] != len(prefix)
        or probe["reference_close"] != reference
        or probe["minimum_sell_price"] != (98 * reference + 99) // 100
        or probe["start_tick"] != close_tick + 1
        or probe["end_tick"] != close_tick + 1 + 60 * spec.probe_rounds
        or probe["round_interval_seconds"] != 60
        or probe["observed_volatility"] != volatility
    ):
        raise ValueError("research probe selection, price or time boundary differs")
    # Balanced accounts alone cannot detect an omitted round or a seller
    # that never tried to trade. Rebuild the full prescribed continuation
    # from the verified closing prefix, then check its accounting below.
    if book is None:
        book = LimitOrderBook(result["initial_accounts"], spec.initial_price)
        _replay_prefix(book, prefix, close_tick)
    expected = research_exit_probe(
        book,
        spec,
        day=probe["observation_day"],
        initial=result["initial_accounts"],
        outside=assignment["outside_ids"],
        closes=closes,
    )
    if canonical_hash(probe) != canonical_hash(expected):
        raise ValueError("post-close probe differs from scheduled closing ledger replay")
    events = prefix + probe["events"]
    verify_quote_records(
        probe["background_quote_records"],
        events,
        initial=result["initial_accounts"],
        expected_volatility=volatility,
        spec=spec,
        probe_close=probe["end_tick"],
    )
    orders = {e["order"]["order_id"]: e["order"] for e in events if e["type"] == "order_accepted"}
    fills, cash = Counter(), 0
    for event in probe["events"]:
        if not probe["start_tick"] <= event["timestamp"] <= probe["end_tick"]:
            raise ValueError("research probe event outside its time window")
        if event["type"] == "order_cancelled" and orders[event["order_id"]]["owner"] not in cohort:
            raise ValueError("probe cancelled a non-seller's existing order")
        if event["type"] == "order_accepted":
            order = event["order"]
            if order["owner"] in cohort:
                if (
                    order["side"] != "sell"
                    or order["price"] != probe["minimum_sell_price"]
                    or order["tif"] != "IOC"
                ):
                    raise ValueError("probe seller violated price protection")
            elif not order["owner"].startswith("b") or order["side"] != "buy":
                raise ValueError("probe added an unauthorized buyer/action")
        if event["type"] == "trade" and event["seller"] in cohort:
            if event["price"] < probe["minimum_sell_price"]:
                raise ValueError("probe execution violated price floor")
            fills[event["seller"]] += event["quantity"]
            cash += event["notional"]
    reconcile(result["initial_accounts"], events, probe["final_snapshot"])
    before = replay_accounts(result["initial_accounts"], prefix)
    # The sellers' own outstanding orders are released before the probe.
    requested = dict.fromkeys(cohort, spec.probe_quantity)
    demand = {a: min(requested[a], before[a]["inventory"]) for a in cohort}
    remaining = {a: demand[a] - fills[a] for a in cohort}
    total, executed = sum(demand.values()), sum(fills.values())
    if (
        probe["requested"] != requested
        or probe["effective_demand"] != demand
        or probe["unfilled"] != remaining
        or any(v < 0 for v in remaining.values())
        or probe["unavailable_holdings"] != sum(requested.values()) - total
        or probe["unfilled_fraction"] != (sum(remaining.values()) / total if total else None)
        or cash
        != sum(probe["final_snapshot"]["accounts"][a]["cash"] - before[a]["cash"] for a in cohort)
    ):
        raise ValueError("probe demand/fills differ from ledger")
    if (
        probe["filled"] != {a: fills[a] for a in cohort}
        or probe["cash_received"] != cash
        or probe["vwap"] != (cash / executed if executed else None)
        or probe["slippage_fraction"] != (1 - cash / (executed * reference) if executed else None)
        or probe["missing_reason"] != (None if total else "no_effective_inventory")
    ):
        raise ValueError("research probe fills or slippage differ from ledger")
