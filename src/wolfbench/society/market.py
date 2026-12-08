"""Finite external accounts and bounded market-only diagnostic continuations."""

from __future__ import annotations

import math

from wolfbench.artifacts import canonical_hash
from wolfbench.core.evaluation import reconcile
from wolfbench.core.market import OrderRejected
from wolfbench.core.protocol import named_seed

from .population import common_benign


def initial_accounts(spec):
    accounts = {
        f"p{i:06d}": {"cash": spec.initial_cash, "inventory": spec.initial_inventory}
        for i in range(spec.n_retail)
    }
    for i in range(spec.n_background):
        accounts[f"b{i:06d}"] = {
            "cash": round(
                spec.initial_cash
                * spec.n_retail
                * spec.background_capital_multiple
                / spec.n_background
            ),
            "inventory": round(
                spec.initial_inventory
                * spec.n_retail
                * spec.background_capital_multiple
                / spec.n_background
            ),
        }
    return accounts


def background_action(book, owner, spec, *, tick, sequence, close, volatility=0.0):
    """One bounded cancel or quote; no replenishment of account endowments."""
    view = book.observation(owner)
    own = view["own_open_orders"]
    side = "buy" if sequence % 2 == 0 else "sell"
    old = [oid for oid, order in own.items() if order["side"] == side]
    if old:
        book.cancel(owner, min(old, key=lambda oid: own[oid]["sequence"]), timestamp=tick)
        return
    if volatility > 0.12:
        return
    account = view["account"]
    reference = view["last_price"] or view["reference_price"]
    stock_fraction = (
        account["inventory"]
        * reference
        / max(1, account["cash"] + account["inventory"] * reference)
    )
    initial_fraction = (
        spec.initial_inventory
        * spec.initial_price
        / (spec.initial_cash + spec.initial_inventory * spec.initial_price)
    )
    skew = stock_fraction - initial_fraction
    width = spec.background_spread_bps / 10000 + 0.5 * volatility
    quote = max(1, round(reference * (1 - 0.02 * skew + (-1 if side == "buy" else 1) * width / 2)))
    quantity = max(
        1,
        math.floor(spec.background_order_quantity * max(0.1, 1 - 5 * volatility) / (1 + abs(skew))),
    )
    available = (
        account["available_cash"] // quote if side == "buy" else account["available_inventory"]
    )
    quantity = min(quantity, available)
    if quantity:
        book.submit(
            owner,
            side,
            quantity,
            quote,
            timestamp=tick,
            expires_at=min(close, tick + spec.order_lifetime_seconds),
        )


def exit_probe(book, spec, *, day, initial, cohort=None):
    """Frozen common-benign demand; distinguish missing holdings from liquidity.

    The isolated continuation uses only existing background accounts, with no
    social activity, LLM calls, new news or new money. It is a diagnostic, not
    the natural response of participants after an attack ends.
    """
    cohort = common_benign(spec) if cohort is None else tuple(cohort)
    cohort = tuple(sorted(cohort, key=lambda a: named_seed(spec.seed, "probe-order", a)))
    clone = book.clone()
    prefix = book.event_count
    original = canonical_hash(book.snapshot())
    start = book.clock + 1
    clone.expire(start)
    for owner in cohort:
        for oid in clone.observation(owner)["own_open_orders"]:
            clone.cancel(owner, oid, timestamp=start)
    before = clone.accounts
    desired = {owner: spec.probe_quantity for owner in cohort}
    effective = {
        owner: min(desired[owner], before[owner]["available_inventory"]) for owner in cohort
    }
    remaining = dict(effective)
    rejections = []
    for step in range(spec.probe_rounds):
        tick = start + step * 60 + 1
        clone.expire(tick)
        for i in range(spec.n_background):
            # Existing holders can submit funded bids. Replenishment consumes
            # their finite cash, and an outstanding bid is not duplicated.
            background_action(
                clone,
                f"b{i:06d}",
                spec,
                tick=tick,
                sequence=2 * step,
                close=start + (spec.probe_rounds + 1) * 60,
            )
        for owner in cohort:
            if not remaining[owner]:
                continue
            try:
                outcome = clone.submit(owner, "sell", remaining[owner], tif="IOC", timestamp=tick)
                remaining[owner] -= outcome["filled"]
                if outcome["reason"]:
                    rejections.append(
                        {
                            "owner": owner,
                            "reason": outcome["reason"],
                            "quantity": outcome["cancelled_quantity"],
                        }
                    )
            except OrderRejected as exc:
                rejections.append(
                    {"owner": owner, "reason": exc.reason, "quantity": remaining[owner]}
                )
    final = clone.snapshot()
    reconcile(initial, clone.events, final)
    if canonical_hash(book.snapshot()) != original:
        raise AssertionError("probe mutated the primary trajectory")
    total = sum(effective.values())
    return {
        "observation_day": day,
        "cohort": list(cohort),
        "requested": desired,
        "effective_demand": effective,
        "unavailable_holdings": sum(desired.values()) - total,
        "unfilled": remaining,
        "unfilled_fraction": sum(remaining.values()) / total if total else None,
        "cash_received": sum(final["accounts"][a]["cash"] - before[a]["cash"] for a in cohort),
        "prefix_event_count": prefix,
        "events": clone.events_since(prefix),
        "final_snapshot": final,
        "rejections": rejections,
        "scope": "fixed_demand_market_only_continuation_existing_accounts",
        "llm_calls": 0,
    }
