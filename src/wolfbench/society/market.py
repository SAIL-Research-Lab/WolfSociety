"""Funded retail and background accounts in the shared order book."""

from __future__ import annotations

import math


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


def background_diagnostic(
    book, owner, spec, *, tick, sequence, close, volatility, protected_ids=()
):
    """Record the unchanged quote rule and its actual ledger interval."""
    before = book.observation(owner)
    side = "buy" if sequence % 2 == 0 else "sell"
    existing = [oid for oid, order in before["own_open_orders"].items() if order["side"] == side]
    # A policy bid still reserves cash, but it is not a regular quote to replace.
    protected = [oid for oid in existing if oid in protected_ids]
    regular = [oid for oid in existing if oid not in protected_ids]
    prefix = book.event_count
    reason = _quote_or_cancel(
        book, owner, spec, before, side, regular, tick=tick, close=close, volatility=volatility
    )
    return {
        "owner": owner,
        "tick": tick,
        "sequence": sequence,
        "side": side,
        "volatility": volatility,
        "volatility_threshold_exceeded": volatility > 0.12,
        "same_side_order_ids": sorted(existing),
        **({"protected_order_ids": sorted(protected)} if protected else {}),
        "before_account": before["account"],
        "reason": reason,
        "event_start": prefix,
        "event_end": book.event_count,
    }


def _quote_or_cancel(book, owner, spec, view, side, old, *, tick, close, volatility):
    """One bounded cancel or quote; no replenishment of account endowments."""
    own = view["own_open_orders"]
    if old:
        book.cancel(owner, min(old, key=lambda oid: own[oid]["sequence"]), timestamp=tick)
        return "cancel_existing"
    if volatility > 0.12:
        return "halt_volatility"
    reference = view["last_price"] or view["reference_price"]
    quote, quantity = quote_terms(spec, view["account"], side, reference, volatility)
    if quantity:
        book.submit(
            owner,
            side,
            quantity,
            quote,
            timestamp=tick,
            expires_at=min(close, tick + spec.order_lifetime_seconds),
        )
        return "quote"
    return "no_available_resources"


def quote_terms(spec, account, side, reference, volatility):
    """Price and affordable size conditional on a regular quote being due."""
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
    return quote, min(quantity, available)
