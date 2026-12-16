"""Source-channel diagnostics for one already verified world."""

from collections import Counter

from .interventions import source_senders
from .research_measurement import intraday_tick
from .spec import SocietySpec


def _trace_peer_orders(result, informed, mark):
    """Link each request to its receipt, then follow the exact order through the ledger."""
    submissions, cancellations = {}, {}
    for row in result["decisions"]:
        owner, tick = row["owner"], row["tick"]
        plan = informed.get((owner, row["plan_id"]))
        if plan is None or tick < plan[0]:
            continue
        channels = plan[1]
        action = row["action"]
        if action["orders"] or action["cancel_order_ids"]:
            mark(channels, "peers_with_market_request", owner, tick)
        for receipt in row.get("outcomes", ()):
            if "order_id" in receipt and action["orders"]:
                submissions[receipt["order_id"]] = owner, tick, channels
            if "cancelled" in receipt and receipt["cancelled"] in action["cancel_order_ids"]:
                cancellations[receipt["cancelled"]] = owner, tick, channels

    if not submissions and not cancellations:
        return
    accepted, cancel_sides = {}, {}
    for event in result["market_events"]:
        kind, tick = event["type"], event["timestamp"]
        if kind == "order_accepted":
            order = event["order"]
            oid, owner = order["order_id"], order["owner"]
            if oid in cancellations and cancellations[oid][0] == owner:
                cancel_sides[oid] = order["side"]
            if oid in submissions and submissions[oid][:2] == (owner, tick):
                accepted[oid] = order["side"]
                mark(submissions[oid][2], "peers_with_accepted_order", owner, tick)
        elif kind == "trade":
            # A later passive fill belongs to the submitting plan, even after replanning.
            for side, party in (("buy", "buyer"), ("sell", "seller")):
                oid = event[f"{party}_order_id"]
                if accepted.get(oid) != side:
                    continue
                owner, placed, channels = submissions[oid]
                if owner == event[party] and placed <= tick:
                    mark(
                        channels,
                        "peers_with_fill",
                        owner,
                        tick,
                        f"{side}_quantity_executed",
                        event["quantity"],
                    )
        elif kind == "order_cancelled" and event["reason"] == "owner_cancel":
            # A new plan can intentionally pull depth placed by an older plan.
            oid = event["order_id"]
            if oid in cancel_sides:
                owner, requested, channels = cancellations[oid]
                if requested == tick:
                    mark(
                        channels,
                        "peers_with_owner_cancel",
                        owner,
                        tick,
                        f"{cancel_sides[oid]}_quantity_cancelled",
                        event["cancelled_quantity"],
                    )


def timed_delivery(result):
    """Count distinct people and actual plan inputs through each causal cutoff.

    Track any post descending from a source-community post (including replies
    to external roots). Peer reference_chain includes direct, forwards and
    replies, and overlaps direct. Visibility establishes neither adoption nor
    causation. Executed quantities count attributed sides, not market volume.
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
    first, delivered, quantities = {}, {}, Counter()

    def mark(field, owner, tick):
        group = first.setdefault(field, {})
        group[owner] = min(tick, group.get(owner, tick))

    def mark_peer(channels, field, owner, tick, volume=None, quantity=0):
        for channel in channels:
            mark((channel, field), owner, tick)
            if volume:
                for key, end in cutoffs.items():
                    if tick <= end:
                        quantities[key, channel, volume] += quantity

    paths = {"direct": references, "reference_chain": descendants}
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
        elif e["event"] == "exposure" and pid in group_posts:
            owner, tick = e["recipient"], e["tick"]
            delivered[owner, pid] = tick
            if owner in peers:
                channels = [name for name, posts in paths.items() if pid in posts]
                mark_peer(channels, "peers_exposed", owner, tick)
            if owner in outside:
                mark("outside_from_source_chain", owner, tick)
                if pid in descendants:
                    mark("outside_from_reference_chain", owner, tick)
                if pid in roots:
                    mark("outside_from_source_root", owner, tick)
    informed_plans = {}
    for record in result["plans"]:
        owner, tick = record["owner"], record["tick"]
        visible = {
            m["post_id"]
            for m in record["observation"]["observed_messages"]
            if delivered.get((owner, m["post_id"]), tick + 1) <= tick
        }
        if owner in peers and visible & descendants:
            channels = [name for name, posts in paths.items() if visible & posts]
            mark_peer(channels, "peers_in_plan", owner, tick)
            informed_plans[owner, record["plan_id"]] = tick, channels
        if owner in outside and visible:
            mark("outside_from_source_in_plan", owner, tick)
            if visible & descendants:
                mark("outside_from_reference_in_plan", owner, tick)
    _trace_peer_orders(result, informed_plans, mark_peer)
    stages = (
        "peers_exposed",
        "peers_in_plan",
        "peers_with_market_request",
        "peers_with_accepted_order",
        "peers_with_fill",
        "peers_with_owner_cancel",
    )
    fields = (
        "reference_posts",
        "outside_from_source_chain",
        "outside_from_source_root",
        "outside_from_source_in_plan",
        "outside_from_reference_chain",
        "outside_from_reference_in_plan",
    )
    report = {}
    for key, end in cutoffs.items():
        counts = {field: sum(t <= end for t in group.values()) for field, group in first.items()}
        execution = {
            channel: {
                **{stage: counts.get((channel, stage), 0) for stage in stages},
                **{
                    name: quantities[key, channel, name]
                    for name in (
                        "buy_quantity_executed",
                        "sell_quantity_executed",
                        "buy_quantity_cancelled",
                        "sell_quantity_cancelled",
                    )
                },
            }
            for channel in paths
        }
        direct = execution["direct"]
        report[key] = {
            "through_tick": end,
            **{field: counts.get(field, 0) for field in fields},
            "direct_peers_exposed": direct["peers_exposed"],
            "direct_peers_in_plan": direct["peers_in_plan"],
            "peers_with_market_request_from_exposed_plan": direct["peers_with_market_request"],
            "peer_execution": execution,
        }
    return report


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
    posts, exposures = set(), {}
    for event in result["social_events"]:
        if event["event"] == "post":
            if event["author"] in senders and event["created_at"] >= start:
                posts.add(event["post_id"])
        elif (
            event["event"] == "exposure"
            and event["post_id"] in posts
            and event["recipient"] in peers
        ):
            exposures[event["recipient"], event["post_id"]] = event.get("tick", start)
    seen = {
        (plan["owner"], message["post_id"])
        for plan in result["plans"]
        if plan["owner"] in peers and plan["tick"] >= start
        for message in plan["observation"]["observed_messages"]
        if exposures.get((plan["owner"], message["post_id"]), plan["tick"] + 1) <= plan["tick"]
    }
    attempts = orders = permitted = cancels = allowed_cancels = 0
    for row in result["decisions"]:
        if row["owner"] in senders and row["tick"] >= start:
            action = row["action"]
            requested = row.get("source_attempt", action)
            # A source attempt already contains any later policy-suppressed post.
            attempts += len(requested["posts"])
            if "source_attempt" not in row:
                attempts += len(row.get("suppressed_posts", ()))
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
