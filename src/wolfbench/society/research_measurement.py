"""Versioned fixed-demand research probes, not natural exit behaviour or welfare."""

from collections import Counter

import numpy as np

from wolfbench.artifacts import canonical_hash
from wolfbench.core.evaluation import reconcile, replay_accounts
from wolfbench.core.protocol import named_seed

from .market import background_diagnostic

VERSION = "outside_seller_probe_v1"


def observed_volatility(spec, closes):
    return float(np.std(np.diff(np.log([spec.initial_price, *closes[-5:]])))) if closes else 0.0


def seller_cohort(spec, outside):
    ids = sorted(outside, key=lambda a: (named_seed(spec.seed, "research-exit-sellers", a), a))
    if not ids or len(ids) % 4:
        raise ValueError("research seller sample requires an outside population divisible by four")
    return ids[: len(ids) // 4]


def research_exit_probe(book, spec, *, day, initial, outside, closes):
    cohort = seller_cohort(spec, outside)
    clone = book.clone()
    original = canonical_hash(book.snapshot())
    prefix, start = book.event_count, book.clock + 1
    reference = closes[-1]
    floor = (98 * reference + 99) // 100
    end = start + spec.probe_rounds * 60
    volatility = observed_volatility(spec, closes)
    clone.expire(start)
    # Release only the prespecified sellers' commitments. Other participants'
    # bids stay eligible, with their original funds, expiry and price limits.
    for owner in cohort:
        for oid in clone.observation(owner)["own_open_orders"]:
            clone.cancel(owner, oid, timestamp=start)
    before = clone.accounts
    requested = {a: spec.probe_quantity for a in cohort}
    effective = {a: min(requested[a], before[a]["available_inventory"]) for a in cohort}
    remaining, quotes, rejections = dict(effective), [], []
    for step in range(spec.probe_rounds):
        tick = start + step * 60 + 1
        clone.expire(tick)
        for i in range(spec.n_background):
            owner = f"b{i:06d}"
            # Preserve all other legal bids, including existing background bids.
            if any(
                o["side"] == "buy" for o in clone.observation(owner)["own_open_orders"].values()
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
                )
            )
        for owner in cohort:
            if remaining[owner]:
                outcome = clone.submit(
                    owner, "sell", remaining[owner], floor, tif="IOC", timestamp=tick
                )
                remaining[owner] -= outcome["filled"]
                if outcome["reason"]:
                    rejections.append(
                        {
                            "owner": owner,
                            "reason": outcome["reason"],
                            "quantity": outcome["cancelled_quantity"],
                        }
                    )
    clone.expire(end)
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
        "end_tick": end,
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


def verify_quote_records(records, events, *, initial, expected_volatility=None):
    """Check rule triggers and actions against their recorded ledger slices."""
    previous = -1
    cursor, orders = 0, {}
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
        expected = (
            "cancel_existing"
            if row["same_side_order_ids"]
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
            len(cancels) != 1 or cancels[0]["order_id"] not in row["same_side_order_ids"]
        ):
            raise ValueError("background cancellation lacks its recorded order")
        if any(
            e["order"]["owner"] != row["owner"] or e["order"]["side"] != row["side"]
            for e in admissions
        ):
            raise ValueError("background quotation ownership differs")


def verify_research_probe(probe, result, spec, assignment):
    if probe.get("measurement_version") != VERSION:
        raise ValueError("research world requires its versioned exit measurement")
    if probe["observation_day"] not in spec.probe_days or probe["llm_calls"] != 0:
        raise ValueError("unscheduled/online probe")
    cohort = seller_cohort(spec, assignment["outside_ids"])
    idx = spec.warmup_days + probe["observation_day"] - 1
    close_tick = spec.session(idx)[1]
    prefix = [e for e in result["market_events"] if e["timestamp"] <= close_tick]
    reference = result["daily"][idx]["close"]
    volatility = observed_volatility(spec, [d["close"] for d in result["daily"][: idx + 1]])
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
    events = prefix + probe["events"]
    verify_quote_records(
        probe["background_quote_records"],
        events,
        initial=result["initial_accounts"],
        expected_volatility=volatility,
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
