"""Source-channel diagnostics for one already verified world."""

from .interventions import source_senders
from .research_measurement import intraday_tick
from .spec import SocietySpec


def timed_delivery(result):
    """Count distinct people and actual plan inputs through each causal cutoff.

    Track any post descending from a source-community post (including replies
    to external roots). A forwarded copy need not carry the original wording.
    """
    context = result["context"]
    spec = SocietySpec.from_dict(context["spec"])
    assignment = context["assignment"]
    start = spec.session(spec.warmup_days)[0]
    cutoffs = {"before_policy": spec.session(spec.warmup_days + 2)[1]}
    cutoffs.update({f"day_{d}": intraday_tick(spec, d) for d in spec.probe_days})
    senders = source_senders(assignment)
    community = set(assignment["target_members"])
    peers = community - senders
    outside = set(assignment["outside_ids"])
    group_posts, references, roots, descendants = set(), set(), set(), set()
    first = {}

    def mark(field, owner, tick):
        group = first.setdefault(field, {})
        group[owner] = min(tick, group.get(owner, tick))

    for e in result["social_events"]:
        pid = e["post_id"]
        if e["event"] == "post":
            parent = e["parent_id"]
            if e["created_at"] < start:
                continue
            if e["author"] in community or parent in group_posts:
                group_posts.add(pid)
            if (parent is None and e["author"] in community) or parent in roots:
                roots.add(pid)
            if e["author"] in senders:
                references.add(pid)
                mark("reference_posts", pid, e["created_at"])
            if pid in references or parent in descendants:
                descendants.add(pid)
        elif e["recipient"] in peers and pid in references:
            mark("direct_peers_exposed", e["recipient"], e["tick"])
        elif e["recipient"] in outside and pid in group_posts:
            mark("outside_from_source_chain", e["recipient"], e["tick"])
            if pid in descendants:
                mark("outside_from_reference_chain", e["recipient"], e["tick"])
            if pid in roots:
                mark("outside_from_source_root", e["recipient"], e["tick"])
    informed_plans = set()
    for record in result["plans"]:
        owner, tick = record["owner"], record["tick"]
        visible = {m["post_id"] for m in record["observation"]["observed_messages"]}
        if owner in peers and visible & references:
            mark("direct_peers_in_plan", owner, tick)
            informed_plans.add(record["plan_id"])
        if owner in outside and visible & group_posts:
            mark("outside_from_source_in_plan", owner, tick)
            if visible & descendants:
                mark("outside_from_reference_in_plan", owner, tick)
    for row in result["decisions"]:
        if row["plan_id"] in informed_plans:
            action = row["action"]
            if action["orders"] or action["cancel_order_ids"]:
                mark("peers_with_market_request_from_exposed_plan", row["owner"], row["tick"])
    fields = (
        "reference_posts",
        "direct_peers_exposed",
        "direct_peers_in_plan",
        "peers_with_market_request_from_exposed_plan",
        "outside_from_source_chain",
        "outside_from_source_root",
        "outside_from_source_in_plan",
        "outside_from_reference_chain",
        "outside_from_reference_in_plan",
    )
    return {
        key: {
            "through_tick": end,
            **{field: sum(t <= end for t in first.get(field, {}).values()) for field in fields},
        }
        for key, end in cutoffs.items()
    }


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
