"""Audit agent-authored state against saved plans, exposures and actual receipts.

This checks provenance and permission boundaries, not the truth of subjective
beliefs, natural-language notes, inferred motives or human likeness.
"""

from collections import Counter, defaultdict

from wolfbench.artifacts import canonical_hash
from wolfbench.core.market import LimitOrderBook

from .autonomy import (
    AgentJournal,
    AutonomousPlan,
    execute_autonomous_plan,
    private_experiences,
    validate_autonomous_plan,
)
from .behaviour import BeliefState
from .interventions import source_senders
from .research_measurement import _execution_cursor, _replay_prefix


def _immediate_receipt(order, stream):
    """Read the incoming order's response before later resting fills, even at the same tick."""
    oid = order["order_id"]
    for event in stream:
        kind = event["type"]
        if kind == "trade" or (kind == "order_filled" and event["order_id"] != oid):
            continue  # Maker fills may precede the incoming order's own response.
        if event.get("order_id") != oid or event["timestamp"] != order["timestamp"]:
            break
        if kind == "order_resting":
            filled = order["quantity"] - event["remaining"]
            status = "partially_filled" if filled else "open"
        elif kind in ("order_filled", "order_cancelled"):
            filled = event["filled"]
            status = "filled" if kind == "order_filled" else "cancelled"
        else:
            break
        return dict(order_id=oid, filled=filled, status=status, reason=event.get("reason"))
    raise ValueError("missing immediate retail order receipt")


def _retail_requests(events, traders, accepted):
    """Bind every retail request and immediate outcome to its pre-action ledger cursor."""
    stream = iter(events)
    for event in stream:
        kind, tick = event["type"], event["timestamp"]
        cursor = event["event_id"] - 1
        if kind == "order_cancelled" and event["reason"] == "owner_cancel":
            oid = event["order_id"]
            owner = accepted[oid]["owner"]
            if owner in traders:
                yield owner, tick, [], [oid], None, cursor, [{"cancelled": oid}]
        elif kind in ("order_accepted", "order_rejected"):
            order = event.get("order", event)
            owner = order["owner"]
            if owner not in traders:
                continue
            if kind == "order_rejected":
                outcome = {"rejected": event["reason"]}
                if "order_id" in event:
                    yield owner, tick, [], [event["order_id"]], None, cursor, [outcome]
                    continue
            else:
                outcome = _immediate_receipt(order, stream)
            terms = {key: order[key] for key in ("side", "quantity", "price", "tif")}
            yield owner, tick, [terms], [], order["expires_at"], cursor, [outcome]


def _verify_bounds(plan, action, tick, expiry, price):
    """Check bounds on the shared executor independently of action replay."""
    if tick >= expiry and any(action.values()):
        raise ValueError("expired autonomous plan issued a new action")
    if plan.trade_intent == "hold" and action["orders"]:
        raise ValueError("a hold intention was converted into a trade")
    if any(oid not in plan.cancel_order_ids for oid in action["cancel_order_ids"]):
        raise ValueError("executor injected an unchosen cancellation")
    for order in action["orders"]:
        expected_price = max(
            1,
            round(
                price * (1 + (1 if order["side"] == "buy" else -1) * plan.limit_offset_bps / 10000)
            ),
        )
        if (
            order["quantity"] > plan.order_quantity
            or order["tif"] != plan.time_in_force
            or order["price"] != expected_price
        ):
            raise ValueError("executor changed the chosen quantity, limit or time in force")
    for post in action["posts"]:
        expected_post = {
            "sentiment": plan.sentiment,
            "kind": {"original": "original", "forward": "forward", "challenge": "reply"}.get(
                plan.social_action
            ),
            "parent_id": plan.parent_id or None,
            "stance": "challenge" if plan.social_action == "challenge" else "endorse",
            "text": plan.text,
        }
        if plan.social_action == "none" or post != expected_post:
            raise ValueError("executor injected a post or changed its authored content")


def _verify_executions(result, spec, traders, plans):
    """Rebuild each trader's executable action at its delayed activation, including idle ones."""
    context = result["context"]
    channel = context["mechanism"]["source_channel"]
    cohort = source_senders(context["assignment"]) if channel != "both" else set()
    fields = {"source_attempt", "source_market_cursor"}
    if cohort:
        wakes = sorted(
            (r["tick"] + traders[r["owner"]].profile.reaction_delay_seconds, r["owner"])
            for r in result["belief_observations"]
            if r["owner"] in cohort and r["day"] >= spec.warmup_days
        )
        if wakes != sorted(
            (r["tick"], r["owner"])
            for r in result["decisions"]
            if r["owner"] in cohort and r["day"] >= spec.warmup_days
        ):
            raise ValueError("source decisions differ from the scheduled activations")

    support_ids = {
        e["order_id"]
        for e in result.get("policy_events", ())
        if e["event"] == "support_bid" and e["order_id"]
    }
    stopped = result.get("policy", {}).get("stop_ids", ())
    events = result["market_events"]
    accepted = {e["order"]["order_id"]: e["order"] for e in events if e["type"] == "order_accepted"}
    requests = _retail_requests(events, traders, accepted)
    book = LimitOrderBook(result["initial_accounts"], spec.initial_price)
    memories, slots, posts = defaultdict(BeliefState), Counter(), []
    posts_per_plan = Counter()
    cursor = 0
    for decision in result["decisions"]:
        owner, day = decision["owner"], decision["day"]
        record, plan = plans[decision["plan_id"]]
        tick, action = decision["tick"], decision["action"]
        if (
            record["owner"] != owner
            or record["day"] != day
            or record["tick"] + traders[owner].profile.reaction_delay_seconds > tick
        ):
            raise ValueError("execution references another participant's or a future plan")
        cursor = _execution_cursor(events, cursor, tick, support_ids)
        _replay_prefix(book, events, tick, stop=cursor)
        if book.event_count != cursor or book.clock != tick:
            raise ValueError("execution tick differs from the seeded schedule or ledger")
        market = record["observation"]["market"]
        memory = memories[owner]
        memory.last_plan_price = market["last_price"] or market["reference_price"]
        close = spec.session(day)[1]
        expiry = min(record["tick"] + plan.valid_for_seconds, close)
        attempt = execute_autonomous_plan(
            plan,
            traders[owner],
            memory,
            AgentJournal(valid_until=expiry),
            book.observation(owner),
            plan_id=decision["plan_id"],
        )
        restricted = owner in cohort and day >= spec.warmup_days
        subject = "source" if restricted else "retail"
        if restricted:
            if not fields.issubset(decision):
                raise ValueError("missing source permission evidence")
            saved = decision["source_market_cursor"]
            if type(saved) is not int or saved != cursor:
                raise ValueError("source market cursor differs from execution time")
            if attempt != decision["source_attempt"]:
                raise ValueError("source attempt differs from the plan and execution ledger")
            attempt = {
                key: value
                if channel == ("messages_only" if key == "posts" else "orders_only")
                else []
                for key, value in attempt.items()
            }
        elif fields.intersection(decision):
            raise ValueError("source permissions applied outside the preassigned cohort or period")
        # A bridge sender can try to trade and post in one plan. The day-one
        # gate rejects the order; the day-four policy can also stop the post.
        suppressed = []
        if day >= spec.warmup_days + 3 and owner in stopped:
            suppressed = attempt["posts"]
            attempt = {**attempt, "posts": []}
        if ("suppressed_posts" in decision) != bool(suppressed) or decision.get(
            "suppressed_posts", []
        ) != suppressed:
            raise ValueError("suppressed posts differ from the chosen plan")
        if restricted:
            for post in attempt["posts"]:
                posts.append(
                    dict(
                        event="post",
                        author=owner,
                        created_at=tick,
                        post_id=f"{owner}:{tick}:{slots[owner, day]}",
                        **post,
                    )
                )
            slots[owner, day] += 1
        orders, cancels = action["orders"], action["cancel_order_ids"]
        if orders or cancels:
            expires = None
            if orders and plan.time_in_force == "GTC":
                expires = min(close, tick + plan.order_lifetime_seconds)
            expected = (owner, tick, orders, cancels, expires, cursor, decision["outcomes"])
            if next(requests, None) != expected:
                raise ValueError(
                    f"{subject} request or immediate receipt differs from exchange ledger"
                )
            # Include this instruction and its resulting trades before the next
            # execution, even when the next trader acts in this same second.
            cursor += 1
        elif decision["outcomes"]:
            raise ValueError(f"{subject} receipt without a market request")
        if action != attempt:
            raise ValueError(f"{subject} action differs from the executable plan")
        _verify_bounds(plan, action, tick, expiry, memory.last_plan_price)
        posts_per_plan[decision["plan_id"]] += len(action["posts"])
    if next(requests, None) is not None:
        raise ValueError("unrecorded retail order or cancellation")
    if any(count > 1 for count in posts_per_plan.values()):
        raise ValueError("autonomous plan posted more than once")
    start = spec.session(spec.warmup_days)[0]
    if posts != [
        e
        for e in result["social_events"]
        if e["event"] == "post" and e["author"] in cohort and e["created_at"] >= start
    ]:
        raise ValueError("source posts differ from the social ledger")


def verify_autonomy(result, spec, traders, protocol, deliveries):
    events = result["market_events"]
    index, order_owners = 0, {}
    receipts, prior, notes = defaultdict(list), {}, defaultdict(list)
    trusts, delivery_offsets = defaultdict(dict), defaultdict(int)
    received = defaultdict(list)
    for (owner, tick), messages in sorted(deliveries.items(), key=lambda item: item[0][1]):
        received[owner].extend((tick, m["author"]) for m in messages)
    expected_trust_events = []
    plans = {}
    llms = set(result["context"]["llm_ids"])
    for record in result["plans"]:
        owner, tick = record["owner"], record["tick"]
        obs = record["observation"]
        plan = AutonomousPlan(**record["plan"])
        validate_autonomous_plan(plan, obs)
        if obs["session_close_tick"] != spec.session(record["day"])[1]:
            raise ValueError("autonomous plan has a false session boundary")
        expected_permissions = {
            "max_order_quantity": traders[owner].profile.order_quantity_cap,
            "max_order_lifetime_seconds": spec.order_lifetime_seconds,
            "max_stock_fraction": traders[owner].profile.max_stock_fraction,
            "one_market_action_per_activation": True,
            "one_post_per_plan": True,
            "no_borrowing_or_shorting": True,
            "memory_event_limit": protocol.memory_events,
            "memory_note_limit": protocol.memory_notes,
        }
        if obs["action_permissions"] != expected_permissions:
            raise ValueError("autonomous permissions differ from the frozen population")
        cursor = obs["experience_ledger_cursor"]
        if type(cursor) is not int or not index <= cursor <= len(events):
            raise ValueError("invalid or backwards experience cursor")
        while index < cursor:
            event = events[index]
            if event["timestamp"] > tick:
                raise ValueError("future event in private experience memory")
            for recipient, receipt in private_experiences(event, order_owners):
                receipts[recipient].append(receipt)
                receipts[recipient] = receipts[recipient][-protocol.memory_events :]
            index += 1
        if index < len(events) and events[index]["timestamp"] < tick:
            raise ValueError("experience cursor omits already public ledger time")
        if obs["recent_own_experiences"] != receipts[owner]:
            raise ValueError("private experience differs from the participant's ledger receipts")
        previous = prior.get(owner)
        if canonical_hash(obs["previous_plan"]) != canonical_hash(previous):
            raise ValueError("previous plan differs from the participant's own history")
        if obs["self_authored_notes"] != notes[owner]:
            raise ValueError("self-authored memories differ from earlier accepted plans")
        expected_belief = {
            "expected_return": previous["belief_return"] if previous else 0.0,
            "confidence": previous["confidence"] if previous else 0.0,
        }
        if obs["subjective_belief"] != expected_belief:
            raise ValueError("subjective belief was not authored by the preceding plan")
        if owner in llms:
            if obs["social_belief"] != 0:
                raise ValueError("autonomous LLM received a handcrafted social score")
            pending = received[owner]
            j = delivery_offsets[owner]
            while j < len(pending) and pending[j][0] <= tick:
                trusts[owner].setdefault(pending[j][1], 0.5)
                j += 1
            delivery_offsets[owner] = j
            if obs["source_trust"] != trusts[owner]:
                raise ValueError("autonomous LLM source trust was not its own prior revision")
        for source, trust in sorted(plan.trust_updates.items()):
            before = obs["source_trust"][source]
            if before != trust:
                expected_trust_events.append(
                    {
                        "tick": tick,
                        "recipient": owner,
                        "source": source,
                        "before": before,
                        "after": trust,
                        "plan_id": record["plan_id"],
                        "evidence": "controller_subjective_revision_not_verified_truth",
                    }
                )
            if owner in llms:
                trusts[owner][source] = trust
        notes[owner].append(
            {"tick": tick, "note": plan.memory_note, "objective_response": plan.objective_response}
        )
        notes[owner] = notes[owner][-protocol.memory_notes :]
        prior[owner] = record["plan"]
        plans[record["plan_id"]] = (record, plan)
    recorded_revisions = [r for r in result["trust_events"] if r.get("plan_id")]
    if recorded_revisions != expected_trust_events or any(
        r["recipient"] in llms and not r.get("plan_id") for r in result["trust_events"]
    ):
        raise ValueError("autonomous trust revisions differ from accepted plans")

    _verify_executions(result, spec, traders, plans)
    return {
        "own_receipts_checked": True,
        "authored_memory_checked": True,
        "subjective_trust_checked": True,
        "execution_intentions_checked": True,
    }
