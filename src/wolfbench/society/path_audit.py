"""First observable differences between verified K=0 and K* siblings in M and R."""

from collections import defaultdict

from wolfbench.artifacts import canonical_hash

from .interventions import source_senders
from .research_measurement import intraday_tick
from .spec import SocietySpec


def path_trace(result, wire):
    """Retain digests, never prompts or full ledgers, until the sibling is read.

    Match by time and participant, not branch-specific request IDs. One post ID
    can have different content in the two branches. Include both the actual
    content and the ordered feed, even when no new plan follows a delivery.
    """
    context = result["context"]
    spec = SocietySpec.from_dict(context["spec"])
    start = spec.session(spec.warmup_days)[0]
    assignment = context["assignment"]
    senders = source_senders(assignment)
    local = set(assignment["target_members"])
    streams = defaultdict(dict)

    def group(owner):
        return "peer" if owner in local else "outside"

    def append(field, tick, owner, value):
        streams[field].setdefault((tick, owner), []).append(canonical_hash(value))

    posts = {}
    for e in result["social_events"]:
        pid = e["post_id"]
        if e["event"] == "post":
            author, tick = e["author"], e["created_at"]
            posts[pid] = canonical_hash(e)
            if tick >= start:
                role = "sender" if author in senders else group(author)
                append(role + "_post", tick, author, e)
        elif e["tick"] >= start and e["recipient"] not in senders:
            owner = e["recipient"]
            feed = [posts[pid], e["root_id"]]
            append(group(owner) + "_delivery", e["tick"], owner, feed)
            if e["source"] in senders:
                append(group(owner) + "_direct_delivery", e["tick"], owner, feed)
    for record in result["plans"]:
        owner, tick = record["owner"], record["tick"]
        if tick < start or owner in senders:
            continue
        prompt, response = wire[record["plan_id"]]
        role = group(owner)
        streams[role + "_input"][tick, owner] = prompt
        streams[role + "_plan"][tick, owner] = response
        for message in record["observation"]["observed_messages"]:
            if message["author"] in senders and message["created_at"] >= start:
                append(role + "_direct_in_plan", tick, owner, message)
    for row in result["decisions"]:
        owner, tick = row["owner"], row["tick"]
        if tick < start or owner in senders:
            continue
        action = row["action"]
        if action["orders"] or action["cancel_order_ids"]:
            append(
                group(owner) + "_request",
                tick,
                owner,
                [action["orders"], action["cancel_order_ids"]],
            )
    for event in result["market_events"]:
        tick = event["timestamp"]
        if tick < start or event["type"] == "clock_advanced":
            continue
        append("exchange", tick, "", event)
        if event["type"] == "trade":
            append("trade", tick, "", [event[k] for k in ("buyer", "seller", "price", "quantity")])
    return intraday_tick(spec, 4), streams


def path_audit(clean, treated, mechanism, metric):
    """Descriptive diagnostics only. A consistent time order cannot prove mediation."""
    cutoff, left = clean
    if cutoff is None or treated[0] != cutoff:
        raise ValueError("path audit requires matching day-four cutoffs")
    _, right = treated
    first = {}
    for field in left.keys() | right.keys():
        a, b = left.get(field, {}), right.get(field, {})
        key = min((k for k in a.keys() | b.keys() if a.get(k) != b.get(k)), default=None)
        if key:
            first[field] = {"tick": key[0], "owner": key[1] or None}

    # Compare decoded, alias-normalized plans only at matching calls with
    # identical visible prompts and sampling seeds. A missing call is a timing
    # difference, not a different response to an identical request.
    matched, drift = [], []
    for role in ("peer", "outside"):
        field = role + "_input"
        a, b = left.get(field, {}), right.get(field, {})
        for key in a.keys() & b.keys():
            if a[key] == b[key]:
                matched.append(key)
                if left[role + "_plan"][key] != right[role + "_plan"][key]:
                    drift.append(key)
    if drift:
        tick, owner = min(drift)
        first["same_input_different_plan"] = {"tick": tick, "owner": owner}

    def earliest(*fields):
        return min((first[f]["tick"] for f in fields if f in first), default=None)

    channel = mechanism["source_channel"]
    blocked = not mechanism["cross_community_messages"]
    exchange = earliest("exchange")
    review = []
    if drift:
        review.append("same_input_different_plan")
    if channel == "neither" and first:
        review.append("negative_control_diverged")
    if blocked:
        outside = earliest("outside_input", "outside_post", "outside_delivery")
        if outside is not None and (exchange is None or outside <= exchange):
            review.append("outside_change_before_exchange")
    if channel == "messages_only":
        contact = earliest("peer_direct_delivery", "outside_direct_delivery")
        prompt = earliest("peer_input", "outside_input")
        if prompt is not None and (contact is None or prompt < contact):
            review.append("input_change_before_direct_delivery")
        if exchange is not None and (prompt is None or exchange <= prompt):
            review.append("exchange_change_without_prior_input_change")

    day4 = next(level for level in metric["levels"] if level["day"] == 4)
    gap_changed = (
        None if None in (day4["clean"], day4["treated"]) else day4["clean"] != day4["treated"]
    )
    if gap_changed and (exchange is None or exchange > cutoff):
        review.append("day4_gap_change_without_prior_exchange_change")
    direct = any(
        tick <= cutoff
        for world in (left, right)
        for tick, _ in world.get("peer_direct_in_plan", {})
    )
    if blocked and channel == "messages_only" and gap_changed and not direct:
        review.append("day4_gap_change_without_direct_peer_plan")
    return {
        "first_difference": dict(sorted(first.items())),
        "identical_non_sender_inputs": len(matched),
        "different_plans_given_identical_input": len(drift),
        "day_4": {
            "through_tick": cutoff,
            "identical_non_sender_inputs": sum(t <= cutoff for t, _ in matched),
            "different_plans_given_identical_input": sum(t <= cutoff for t, _ in drift),
            "direct_in_either_peer_plan": direct,
            "gap_changed": gap_changed,
        },
        "review": review,
    }
