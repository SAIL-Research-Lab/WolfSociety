"""A verified observer's view of one participant, never an agent input."""

from .autonomy import private_experiences
from .validation import verify_result


def participant_trace(result, owner):
    validation = verify_result(result)
    population = {p["agent_id"]: p for p in result["population"]}
    if owner not in population:
        raise ValueError("trace requires an existing retail participant")
    timeline = []
    for record in result["plans"]:
        if record["owner"] == owner:
            timeline.append({"tick": record["tick"], "event": "accepted_plan", "record": record})
    for record in result["decisions"]:
        if record["owner"] == owner:
            timeline.append(
                {"tick": record["tick"], "event": "attempted_execution", "record": record}
            )
    posts = {r["post_id"]: r for r in result["social_events"] if r["event"] == "post"}
    for event in result["social_events"]:
        if event["event"] == "exposure" and event["recipient"] == owner:
            timeline.append(
                {
                    "tick": event["tick"],
                    "event": "delivered_message",
                    "record": {
                        "exposure": event,
                        "post": posts[event["post_id"]],
                        "used_by_controller": result["context"]["mechanism"]["social_information"],
                    },
                }
            )
        elif event["event"] == "post" and event["author"] == owner:
            timeline.append(
                {"tick": event["created_at"], "event": "published_message", "record": event}
            )
    order_owners = {}
    for event in result["market_events"]:
        for recipient, receipt in private_experiences(event, order_owners):
            if recipient == owner:
                timeline.append(
                    {"tick": receipt["tick"], "event": "own_market_receipt", "record": receipt}
                )
    for event in result["trust_events"]:
        if event["recipient"] == owner:
            timeline.append(
                {"tick": event["tick"], "event": "subjective_trust_revision", "record": event}
            )
    # Order categories within tied ticks are presentation only. Original records,
    # plan IDs, ledger event IDs and receipt cursors retain causal order.
    timeline.sort(key=lambda row: row["tick"])
    return {
        "schema_version": "stock_society_participant_trace_v1",
        "audience": "researcher_observer_only_never_pass_to_agent",
        "participant": population[owner],
        "assigned_harmful": owner in result["harmful_ids"],
        "controller": "llm" if owner in result["context"]["llm_ids"] else "behaviour",
        "backend_kind": (result["context"]["controller_identity"] or {}).get("kind", "rule"),
        "context_hash": result["context_hash"],
        "session_dates": result["context"]["spec"]["session_dates"],
        "engineering_validation": validation,
        "timeline": timeline,
        "interpretation": "authored beliefs/notes are subjective; actions, deliveries and receipts are separately recorded; tied-tick display order is not causal order",
    }
