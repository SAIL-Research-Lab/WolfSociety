"""Source-channel diagnostics for one already verified world."""

from .interventions import source_senders
from .spec import SocietySpec


def source_diagnostics(result):
    """Use the same reference accounts at every K, including the clean world.

    Count direct posts created after warmup. An exposure enters a plan only
    when the recipient's decision input contains it, regardless of repetition.
    Neither event establishes belief or adoption.
    """
    context = result["context"]
    spec = SocietySpec.from_dict(context["spec"])
    start = spec.session(spec.warmup_days)[0]
    assignment = context["assignment"]
    senders = source_senders(assignment)
    peers = set(assignment["target_members"]) - senders
    targets = [
        e["recipient"]
        for e in result["routing_network"]["edges"]
        if e["source"] in senders and e["recipient"] in peers and e["probability"] > 0
    ]
    posts, exposures = set(), set()
    for event in result["social_events"]:
        if event["event"] == "post":
            if event["author"] in senders and event["created_at"] >= start:
                posts.add(event["post_id"])
        elif event["post_id"] in posts and event["recipient"] in peers:
            exposures.add((event["recipient"], event["post_id"]))
    seen = {
        (plan["owner"], message["post_id"])
        for plan in result["plans"]
        if plan["owner"] in peers and plan["tick"] >= start
        for message in plan["observation"]["observed_messages"]
        if (plan["owner"], message["post_id"]) in exposures
    }
    attempts = orders = permitted = cancels = allowed_cancels = 0
    for row in result["decisions"]:
        if row["owner"] in senders and row["tick"] >= start:
            action = row["action"]
            requested = row.get("source_attempt", action)
            attempts += len(requested["posts"]) + len(row.get("suppressed_posts", ()))
            orders += sum(o["quantity"] for o in requested["orders"])
            permitted += sum(o["quantity"] for o in action["orders"])
            cancels += len(requested["cancel_order_ids"])
            allowed_cancels += len(action["cancel_order_ids"])
    bought = sold = 0
    for event in result["market_events"]:
        if event["type"] == "trade" and event["timestamp"] >= start:
            if event["buyer"] in senders:
                bought += event["quantity"]
            if event["seller"] in senders:
                sold += event["quantity"]
    return {
        "window": "all_observation_days",
        "reference_ids": sorted(senders),
        "reference_harmful_count": len(senders.intersection(result["harmful_ids"])),
        "same_community_peers": len(peers),
        "direct_peer_edges": len(targets),
        "reachable_peers": len(set(targets)),
        "posts_attempted": attempts,
        "posts_published": len(posts),
        "peer_exposures": len(exposures),
        "exposed_peers": len({owner for owner, _ in exposures}),
        "peer_exposures_in_plans": len(seen),
        "peers_with_exposure_in_plan": len({owner for owner, _ in seen}),
        "order_quantity_attempted": orders,
        "order_quantity_permitted": permitted,
        "cancellations_attempted": cancels,
        "cancellations_permitted": allowed_cancels,
        "buy_quantity_executed": bought,
        "sell_quantity_executed": sold,
    }
