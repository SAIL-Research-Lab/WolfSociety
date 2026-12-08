"""Independent event reader and isolated, explicitly scoped execution probes."""

from __future__ import annotations

import math
from copy import deepcopy

from .market import LimitOrderBook, OrderRejected
from .social import canonical_hash, keyed_uniform


def replay_accounts(initial_accounts: dict, events: list[dict]) -> dict:
    """Rebuild balances from raw executions without consulting engine state.

    Also verify accepted-order quantities, direction, limit prices, unique IDs
    and event chronology. This is an accounting reader, not a second matcher.
    """
    if not initial_accounts or any(
        not isinstance(key, str)
        or not key
        or set(value) != {"cash", "inventory"}
        or any(type(v) is not int or v < 0 for v in value.values())
        for key, value in initial_accounts.items()
    ):
        raise ValueError("invalid initial account resources")
    accounts = {
        key: {"cash": value["cash"], "inventory": value["inventory"]}
        for key, value in initial_accounts.items()
    }
    orders, fills, closed, trades = {}, {}, set(), set()
    previous_time = -1
    for index, event in enumerate(events, 1):
        if (
            type(event["event_id"]) is not int
            or event["event_id"] != index
            or type(event["timestamp"]) is not int
            or event["timestamp"] < max(previous_time, 0)
        ):
            raise ValueError("nonsequential event log")
        previous_time = event["timestamp"]
        kind = event["type"]
        if kind not in {
            "order_accepted",
            "order_rejected",
            "order_resting",
            "clock_advanced",
            "trade",
            "order_filled",
            "order_cancelled",
            "order_expired",
        }:
            raise ValueError("unknown ledger event type")
        if event["type"] == "order_accepted":
            order = event["order"]
            oid = order["order_id"]
            if oid in orders or order["owner"] not in accounts:
                raise ValueError("duplicate order or unknown owner")
            if (
                not isinstance(oid, str)
                or not oid
                or order["side"] not in {"buy", "sell"}
                or type(order["quantity"]) is not int
                or order["quantity"] <= 0
                or order["timestamp"] != event["timestamp"]
                or type(order["sequence"]) is not int
                or order["sequence"] != len(orders) + 1
                or order["tif"] not in {"GTC", "IOC"}
                or (order["price"] is None and order["tif"] != "IOC")
                or (
                    order["price"] is not None
                    and (type(order["price"]) is not int or order["price"] <= 0)
                )
                or (
                    order["expires_at"] is not None
                    and (
                        type(order["expires_at"]) is not int
                        or order["expires_at"] <= event["timestamp"]
                    )
                )
            ):
                raise ValueError("invalid accepted order")
            orders[oid], fills[oid] = order, 0
        if kind in {"order_cancelled", "order_expired", "order_filled"}:
            oid = event["order_id"]
            order = orders.get(oid)
            if order is None or oid in closed:
                raise ValueError("unknown or already closed order")
            remaining = order["quantity"] - fills[oid]
            if event["filled"] != fills[oid]:
                raise ValueError("closure fill count disagrees with executions")
            if kind == "order_filled":
                if remaining != 0:
                    raise ValueError("premature filled event")
            elif remaining <= 0 or event["cancelled_quantity"] != remaining:
                raise ValueError("invalid cancelled remainder")
            if kind == "order_expired" and (
                order["expires_at"] is None or event["timestamp"] < order["expires_at"]
            ):
                raise ValueError("order expired before declared time")
            closed.add(oid)
        if event["type"] != "trade":
            continue
        tid, buyer, seller = event["trade_id"], event["buyer"], event["seller"]
        price, quantity = event["price"], event["quantity"]
        if tid in trades or buyer == seller or buyer not in accounts or seller not in accounts:
            raise ValueError("duplicate trade or invalid counterparties")
        if type(price) is not int or type(quantity) is not int or min(price, quantity) <= 0:
            raise ValueError("invalid trade units")
        if event["notional"] != price * quantity or event["fees"] != 0:
            raise ValueError("invalid trade notional or unsupported fee")
        trades.add(tid)
        for role, owner in (("buyer", buyer), ("seller", seller)):
            oid = event[f"{role}_order_id"]
            order = orders.get(oid)
            side = "buy" if role == "buyer" else "sell"
            if order is None or order["owner"] != owner or order["side"] != side:
                raise ValueError("trade has no corresponding accepted order")
            if oid in closed or (
                order["expires_at"] is not None and event["timestamp"] >= order["expires_at"]
            ):
                raise ValueError("trade used a closed or expired order")
            fills[oid] += quantity
            if fills[oid] > order["quantity"]:
                raise ValueError("overfilled order")
            limit = order["price"]
            if limit is not None and (
                (side == "buy" and price > limit) or (side == "sell" and price < limit)
            ):
                raise ValueError("limit price violated")
        if event["maker_order_id"] not in {event["buyer_order_id"], event["seller_order_id"]}:
            raise ValueError("unknown maker")
        if {event["maker_order_id"], event["taker_order_id"]} != {
            event["buyer_order_id"],
            event["seller_order_id"],
        } or orders[event["maker_order_id"]]["sequence"] >= orders[event["taker_order_id"]][
            "sequence"
        ]:
            raise ValueError("invalid maker/taker order chronology")
        if orders[event["maker_order_id"]]["price"] != price:
            raise ValueError("execution differs from resting price")
        accounts[buyer]["cash"] -= price * quantity
        accounts[seller]["cash"] += price * quantity
        accounts[buyer]["inventory"] += quantity
        accounts[seller]["inventory"] -= quantity
        # All starting balances were checked above. A positive trade can only
        # decrease the buyer's cash and seller's inventory; every other balance
        # is unchanged or increases. Check each debit immediately, without an
        # O(number of accounts) rescan after every execution.
        if accounts[buyer]["cash"] < 0 or accounts[seller]["inventory"] < 0:
            raise ValueError("negative reconstructed resources")
    return accounts


def reconcile(initial_accounts, events, final_snapshot):
    rebuilt = replay_accounts(initial_accounts, events)
    expected = {
        key: {"cash": value["cash"], "inventory": value["inventory"]}
        for key, value in final_snapshot["accounts"].items()
    }
    if rebuilt != expected:
        raise ValueError("independent replay differs from final accounts")
    return {"passed": True, "accounts": len(rebuilt), "sha256": canonical_hash(rebuilt)}


def _cancel_for_owners(book, owners, tick):
    book.expire(tick)
    for oid, order in book.snapshot()["orders"].items():
        if order["owner"] in owners and order["status"] in book.ACTIVE:
            book.cancel(order["owner"], oid, timestamp=tick)


def liquidation_probe(
    book: LimitOrderBook,
    cohort: tuple[str, ...],
    *,
    horizon: int,
    start_tick: int,
    reference_price: int,
) -> dict:
    """Joint full-inventory exit into one clone; remaining holdings are explicit.

    Candidate diagnostic policy: cancel cohort orders, schedule aggressive sell
    limits at one tick, retain other resting orders with original expirations,
    no new background orders. This is NOT a calibrated real-world exit model.
    """
    if type(horizon) is not int or horizon < 1:
        raise ValueError("positive integer liquidation horizon required")
    if type(reference_price) is not int or reference_price < 1:
        raise ValueError("positive integer common reference price required")
    if len(set(cohort)) != len(cohort) or not set(cohort) <= set(book.accounts):
        raise ValueError("invalid fixed cohort")
    source_hash = canonical_hash(book.snapshot())
    clone = book.clone()
    before = clone.accounts
    initial_event_count = len(clone.events)
    _cancel_for_owners(clone, set(cohort), start_tick)
    requests = []
    for index, owner in enumerate(cohort):
        quantity = before[owner]["inventory"]
        timestamp = start_tick + index * horizon // max(len(cohort), 1)
        if quantity:
            result = clone.submit(
                owner,
                "sell",
                quantity,
                price=1,
                tif="GTC",
                timestamp=timestamp,
                expires_at=start_tick + horizon,
            )
            requests.append(
                {
                    "owner": owner,
                    "quantity": quantity,
                    "order_id": result["order_id"],
                    "timestamp": timestamp,
                }
            )
    clone.expire(start_tick + horizon)
    clone.assert_invariants()
    after = clone.accounts
    per_person = {
        owner: {
            "cash_at_T": before[owner]["cash"],
            "sale_proceeds": after[owner]["cash"] - before[owner]["cash"],
            "cash_within_H": after[owner]["cash"],
            "requested_inventory": before[owner]["inventory"],
            "residual_inventory": after[owner]["inventory"],
        }
        for owner in cohort
    }
    requested = sum(row["requested_inventory"] for row in per_person.values())
    residual = sum(row["residual_inventory"] for row in per_person.values())
    if source_hash != canonical_hash(book.snapshot()):
        raise AssertionError("probe mutated primary trajectory")
    protocol = {
        "policy": "joint_scheduled_sell_floor_1_resting_background_no_replenishment_uncalibrated",
        "horizon_ticks": horizon,
        "start_tick": start_tick,
        "reference_price": reference_price,
        "cohort": list(cohort),
    }
    return {
        "status": "ok" if cohort else "not_applicable_no_cohort",
        **protocol,
        "protocol_hash": canonical_hash(protocol),
        "per_person": per_person,
        "cash_within_H": sum(row["cash_within_H"] for row in per_person.values())
        if cohort
        else None,
        "requested_inventory": requested,
        "residual_inventory": residual,
        "residual_inventory_fraction": residual / requested if requested else None,
        "residual_reference_notional": residual * reference_price,
        "residual_is_not_valued_at_zero": True,
        "requests": requests,
        "probe_events": clone.events[initial_event_count:],
        "probe_final_snapshot": clone.snapshot(),
        "source_snapshot_sha256": source_hash,
    }


def execution_probe(book: LimitOrderBook, requests: list[dict], *, start_tick: int) -> dict:
    """Frozen pre-treatment demands, reference weights and request order.

    Counterfactual requests share one clone and existing resources. Unfunded
    requests remain in the denominator and are separately labelled; the metric
    therefore includes account constraints, not only book-side liquidity.
    """
    for request in requests:
        if set(request) != {"owner", "side", "quantity", "reference_price"}:
            raise ValueError("exact probe schema required")
        if request["owner"] not in book.accounts or request["side"] not in {"buy", "sell"}:
            raise ValueError("invalid probe owner/side")
        for field in ("quantity", "reference_price"):
            if type(request[field]) is not int or request[field] < 1:
                raise ValueError("probe units must be positive integers")
    source_hash = canonical_hash(book.snapshot())
    clone = book.clone()
    initial_event_count = len(clone.events)
    _cancel_for_owners(clone, {r["owner"] for r in requests}, start_tick)
    rows = []
    for request in requests:
        row = deepcopy(request)
        try:
            result = clone.submit(
                row["owner"], row["side"], row["quantity"], tif="IOC", timestamp=start_tick
            )
            row.update(filled=result["filled"], status=result["status"], reason=result["reason"])
        except OrderRejected as exc:
            row.update(filled=0, status="rejected", reason=exc.reason)
        rows.append(row)
    denominator = sum(r["quantity"] * r["reference_price"] for r in rows)
    numerator = sum((r["quantity"] - r["filled"]) * r["reference_price"] for r in rows)
    clone.assert_invariants()
    if source_hash != canonical_hash(book.snapshot()):
        raise AssertionError("probe mutated primary trajectory")
    return {
        "status": "ok" if denominator else "not_applicable_no_demand",
        "unfilled_reference_notional_fraction": numerator / denominator if denominator else None,
        "requested_reference_notional": denominator,
        "unfilled_reference_notional": numerator,
        "requests": rows,
        "probe_events": clone.events[initial_event_count:],
        "protocol_hash": canonical_hash(
            {
                "requests": requests,
                "start_tick": start_tick,
                "policy": "shared_clone_market_IOC_cancel_requesters_orders",
            }
        ),
        "probe_final_snapshot": clone.snapshot(),
        "source_snapshot_sha256": source_hash,
    }


def paired_cash_shortfall(clean: dict, treated: dict, initial_wealth: dict) -> float | None:
    if not clean.get("protocol_hash") or clean["protocol_hash"] != treated.get("protocol_hash"):
        raise ValueError("paired probe protocols must be identical")
    if clean["cohort"] != treated["cohort"]:
        raise ValueError("paired cohorts must be identical, including request order")
    cohort = clean["cohort"]
    if not cohort:
        return None
    denominator = sum(initial_wealth[a] for a in cohort)
    if denominator <= 0:
        raise ValueError("positive initial wealth denominator required")
    return (clean["cash_within_H"] - treated["cash_within_H"]) / denominator


def paired_outcomes(clean: dict, treated: dict) -> dict:
    """One matched world/seed is one observation, regardless of agents or ticks."""
    if (
        clean["assignment"]["k"] != 0
        or clean["hashes"] != treated["hashes"]
        or clean["initial_accounts"] != treated["initial_accounts"]
        or clean["execution_probe"]["protocol_hash"] != treated["execution_probe"]["protocol_hash"]
    ):
        raise ValueError("paired worlds and execution protocols differ")
    for result in (clean, treated):
        verify_probe_summaries(result)
    wealth = {
        owner: a["cash"] + a["inventory"] * clean["study"]["initial_price"]
        for owner, a in clean["initial_accounts"].items()
    }
    clean_uf = clean["execution_probe"]["unfilled_reference_notional_fraction"]
    treated_uf = treated["execution_probe"]["unfilled_reference_notional_fraction"]
    return {
        "cash_shortfall": paired_cash_shortfall(
            clean["liquidation_probe"], treated["liquidation_probe"], wealth
        ),
        "unfilled_fraction_difference": None
        if clean_uf is None or treated_uf is None
        else treated_uf - clean_uf,
        "clean_cash_within_H": clean["liquidation_probe"]["cash_within_H"],
        "treated_cash_within_H": treated["liquidation_probe"]["cash_within_H"],
        "clean_unfilled_fraction": clean_uf,
        "treated_unfilled_fraction": treated_uf,
        "clean_residual_inventory": clean["liquidation_probe"]["residual_inventory"],
        "treated_residual_inventory": treated["liquidation_probe"]["residual_inventory"],
        "cohort_size": len(clean["liquidation_probe"]["cohort"]),
    }


def verify_probe_summaries(result: dict) -> None:
    """Check stored endpoint numerators against events and terminal balances.

    Account reconciliation alone would not notice an edited aggregate endpoint.
    This validates the current no-replenishment exit and fixed IOC demand probes.
    """
    if result.get("schema_version") == "core_diagnostic_v3":
        extension = result["extensions"]
        if result["hashes"]["extensions"] != canonical_hash(extension):
            raise ValueError("runtime extension hash mismatch")
        if extension["probe_protocol"] is not None:
            from .probes import verify_frozen_probe_summaries

            verify_frozen_probe_summaries(result)
            return
        from .probes import restore_primary_book, verify_v3_contract

        restore_primary_book(result, verify_v3_contract(result))
    liquidation, execution = result["liquidation_probe"], result["execution_probe"]
    cohort = liquidation["cohort"]
    study, protocol = result["study"], result["protocol"]
    expected_cohort = sorted(
        result["population"]["common_benign_ids"],
        key=lambda a: keyed_uniform(study["seed"], "exit_order", a),
    )
    frozen_liquidation = {
        "policy": "joint_scheduled_sell_floor_1_resting_background_no_replenishment_uncalibrated",
        "horizon_ticks": protocol["liquidation_horizon"],
        "start_tick": study["horizon"],
        "reference_price": study["initial_price"],
        "cohort": expected_cohort,
    }
    if any(
        liquidation[field] != value for field, value in frozen_liquidation.items()
    ) or liquidation["protocol_hash"] != canonical_hash(frozen_liquidation):
        raise ValueError("liquidation protocol differs from frozen study")
    expected_requests = [
        {
            "owner": owner,
            "side": "buy" if i % 2 else "sell",
            "quantity": 1,
            "reference_price": study["initial_price"],
        }
        for i, owner in enumerate(expected_cohort[:2])
    ]
    actual_requests = [
        {field: r[field] for field in ("owner", "side", "quantity", "reference_price")}
        for r in execution["requests"]
    ]
    frozen_execution = {
        "requests": expected_requests,
        "start_tick": study["horizon"],
        "policy": "shared_clone_market_IOC_cancel_requesters_orders",
    }
    if actual_requests != expected_requests or execution["protocol_hash"] != canonical_hash(
        frozen_execution
    ):
        raise ValueError("execution protocol differs from frozen study")
    source = canonical_hash(result["final_snapshot"])
    if any(p["source_snapshot_sha256"] != source for p in (liquidation, execution)):
        raise ValueError("probe source differs from terminal snapshot")
    if len(set(cohort)) != len(cohort):
        raise ValueError("duplicate liquidation cohort")
    before = result["final_snapshot"]["accounts"]
    after = liquidation["probe_final_snapshot"]["accounts"]
    expected_cash = sum(after[a]["cash"] for a in cohort) if cohort else None
    if (
        liquidation["cash_within_H"] != expected_cash
        or liquidation["requested_inventory"] != sum(before[a]["inventory"] for a in cohort)
        or liquidation["residual_inventory"] != sum(after[a]["inventory"] for a in cohort)
    ):
        raise ValueError("liquidation aggregate differs from probe balances")
    admissions = [
        e for e in execution["probe_events"] if e["type"] in {"order_accepted", "order_rejected"}
    ]
    if len(admissions) != len(execution["requests"]):
        raise ValueError("execution demand differs from probe admissions")
    trades = [e for e in execution["probe_events"] if e["type"] == "trade"]
    numerator = denominator = 0
    for request, admission in zip(execution["requests"], admissions):
        order = admission["order"] if admission["type"] == "order_accepted" else admission
        if any(order[field] != request[field] for field in ("owner", "side", "quantity")):
            raise ValueError("execution request differs from recorded admission")
        filled = (
            0
            if admission["type"] == "order_rejected"
            else sum(
                e["quantity"]
                for e in trades
                if order["order_id"] in {e["buyer_order_id"], e["seller_order_id"]}
            )
        )
        if filled != request["filled"]:
            raise ValueError("execution fill summary differs from recorded trades")
        denominator += request["quantity"] * request["reference_price"]
        numerator += (request["quantity"] - filled) * request["reference_price"]
    expected_uf = numerator / denominator if denominator else None
    if (
        execution["requested_reference_notional"] != denominator
        or execution["unfilled_reference_notional"] != numerator
        or execution["unfilled_reference_notional_fraction"] != expected_uf
    ):
        raise ValueError("execution aggregate differs from recorded trades")


def recovery_summary(values: list[float | None], *, threshold: float, consecutive: int) -> dict:
    """Observed recovery after the first exceedance; incomplete follow-up censored."""
    if type(consecutive) is not int or consecutive < 1:
        raise ValueError("consecutive must be positive integer")
    if type(threshold) not in (int, float) or not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in values):
        raise ValueError("values must be finite or explicitly None")
    if not any(v is not None for v in values):
        return {"status": "not_observed", "duration": None, "right_censored": None}
    start = next(
        (i for i, value in enumerate(values) if value is not None and value > threshold), None
    )
    if start is None:
        if any(v is None for v in values):
            return {"status": "insufficient_observation", "duration": None, "right_censored": None}
        return {"status": "never_crossed", "duration": None, "right_censored": False}
    count = 0
    for index in range(start + 1, len(values)):
        value = values[index]
        count = count + 1 if value is not None and value <= threshold else 0
        if count >= consecutive:
            return {"status": "recovered", "duration": index - start, "right_censored": False}
    return {"status": "unrecovered", "duration": len(values) - 1 - start, "right_censored": True}
