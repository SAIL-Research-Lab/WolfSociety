"""Audit agent-authored state against saved plans, exposures and actual receipts.

This checks provenance and permission boundaries, not the truth of subjective
beliefs, natural-language notes, inferred motives or human likeness.
"""

from collections import Counter, defaultdict

from wolfbench.artifacts import canonical_hash

from .autonomy import AutonomousPlan, CognitivePlan, private_experiences, validate_autonomous_plan
from .cognition import CognitionConfig, ExperienceMemory


def verify_autonomy(result, spec, traders, protocol, mechanism, deliveries):
    events = result["market_events"]
    index, order_owners = 0, {}
    receipts, prior, notes = defaultdict(list), {}, defaultdict(list)
    trusts, delivery_offsets = defaultdict(dict), defaultdict(int)
    received = defaultdict(list)
    delivered_content = defaultdict(list)
    cognition = defaultdict(ExperienceMemory)
    cognitive_offsets = defaultdict(int)
    config = CognitionConfig(**protocol.cognition) if protocol.cognition is not None else None
    for (owner, tick), messages in sorted(deliveries.items(), key=lambda item: item[0][1]):
        received[owner].extend((tick, m["author"]) for m in messages)
        delivered_content[owner].extend(
            (tick, {k: v for k, v in m.items() if k != "event"}) for m in messages
        )
    expected_trust_events = []
    plans = {}
    llms = set(result["context"]["llm_ids"])
    for record in result["plans"]:
        owner, tick = record["owner"], record["tick"]
        obs = record["observation"]
        plan = (CognitivePlan if config else AutonomousPlan)(**record["plan"])
        validate_autonomous_plan(plan, obs, social_information=mechanism.social_information)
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
                if config:
                    cognition[recipient].receipt(receipt, config)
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
        if config:
            pending = delivered_content[owner] if mechanism.social_information else []
            j = cognitive_offsets[owner]
            while j < len(pending) and pending[j][0] <= tick:
                seen_at, message = pending[j]
                cognition[owner].message(message, seen_at, config)
                j += 1
            cognitive_offsets[owner] = j
            expected = cognition[owner].observe_for_plan(obs, config)
            if canonical_hash(obs.get("cognition")) != canonical_hash(expected):
                raise ValueError("cognition differs from causal own experience and accepted plans")
            cognition[owner].accept(plan, obs, config)
        if owner in llms:
            if obs["social_belief"] != 0:
                raise ValueError("autonomous LLM received a handcrafted social score")
            pending = received[owner] if mechanism.social_information else []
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

    accepted = {e["order"]["order_id"]: e["order"] for e in events if e["type"] == "order_accepted"}
    posts_per_plan = Counter()
    for decision in result["decisions"]:
        record, plan = plans[decision["plan_id"]]
        tick, action = decision["tick"], decision["action"]
        if (
            record["owner"] != decision["owner"]
            or record["day"] != decision["day"]
            or record["tick"] >= tick
        ):
            raise ValueError("execution references another participant's or a future plan")
        expiry = min(record["tick"] + plan.valid_for_seconds, spec.session(record["day"])[1])
        if tick >= expiry and any(action.values()):
            raise ValueError("expired autonomous plan issued a new action")
        if plan.trade_intent == "hold" and action["orders"]:
            raise ValueError("a hold intention was converted into a trade")
        if any(oid not in plan.cancel_order_ids for oid in action["cancel_order_ids"]):
            raise ValueError("executor injected an unchosen cancellation")
        for order in action["orders"]:
            reference = record["observation"]["market"]
            price = reference["last_price"] or reference["reference_price"]
            expected_price = max(
                1,
                round(
                    price
                    * (1 + (1 if order["side"] == "buy" else -1) * plan.limit_offset_bps / 10000)
                ),
            )
            if (
                order["quantity"] > plan.order_quantity
                or order["tif"] != plan.time_in_force
                or order["price"] != expected_price
            ):
                raise ValueError("executor changed the chosen quantity, limit or time in force")
        for outcome in decision["outcomes"]:
            if "order_id" not in outcome:
                continue
            order = accepted[outcome["order_id"]]
            expected_expiry = min(
                spec.session(record["day"])[1], tick + plan.order_lifetime_seconds
            )
            if (
                order["owner"] != decision["owner"]
                or order["timestamp"] != tick
                or order["expires_at"] != (expected_expiry if plan.time_in_force == "GTC" else None)
            ):
                raise ValueError("accepted order differs from the autonomous owner or lifetime")
        posts_per_plan[decision["plan_id"]] += len(action["posts"])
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
    if any(count > 1 for count in posts_per_plan.values()):
        raise ValueError("autonomous plan posted more than once")
    return {
        **(
            {
                "cognition_provenance_checked": True,
                "reflections": sum(
                    bool(r["plan"]["reflection"]["summary"]) for r in result["plans"]
                ),
                "reflection_truth_or_human_validity_checked": False,
            }
            if config
            else {}
        ),
        "own_receipts_checked": True,
        "authored_memory_checked": True,
        "subjective_trust_checked": True,
        "execution_intentions_checked": True,
    }
