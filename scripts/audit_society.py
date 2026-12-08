"""Independent audit and figure-ready propagation counts from saved evidence.

No simulator/controller imports. Counts describe actual recorded delivery, not
belief, persuasion or independently estimated causal influence.
"""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import zstandard


def audit_cognition(world):
    """Independent source ownership/time/citation checks, without simulator imports.

    Exact ranking and archive reconstruction are separately checked by the package
    validator. This audit never interprets a reflection's statement as true.
    """
    protocol = world["context"].get("decision_protocol", {})
    config = protocol.get("cognition")
    if config is None:
        return None
    ledger = {e["event_id"]: e for e in world["market_events"]}
    orders = {
        e["order"]["order_id"]: e["order"] for e in ledger.values() if e["type"] == "order_accepted"
    }
    posts = {e["post_id"]: e for e in world["social_events"] if e["event"] == "post"}
    exposures = defaultdict(list)
    for event in world["social_events"]:
        if event["event"] == "exposure":
            exposures[event["recipient"], event["post_id"]].append(event)
    past = defaultdict(dict)
    reflected_days = set()
    count = 0
    for row in world["plans"]:
        owner, tick, obs, plan = row["owner"], row["tick"], row["observation"], row["plan"]
        context = obs["cognition"]
        assert len(context["memories"]) <= config["retrieve_count"]
        ids = set()
        for selected in context["memories"]:
            record = selected["record"]
            assert record["tick"] <= record["last_accessed"] <= tick
            assert record["memory_id"] not in ids
            ids.add(record["memory_id"])
            value = record["content"]
            if record["kind"] == "receipt":
                e = ledger[value["event_id"]]
                assert e["timestamp"] == record["tick"] == value["tick"]
                assert value["event_id"] <= obs["experience_ledger_cursor"]
                assert record["memory_id"] == f"receipt:{value['event_id']}:{value.get('side', '')}"
                if value["kind"] == "fill":
                    role = "buyer" if value["side"] == "buy" else "seller"
                    assert e[role] == owner and e[f"{role}_order_id"] == value["order_id"]
                    assert e["price"] == value["price"] and e["quantity"] == value["quantity"]
                elif "order_id" in value:
                    assert orders[value["order_id"]]["owner"] == owner
                else:
                    assert e["owner"] == owner
            elif record["kind"] == "message":
                assert world["context"]["mechanism"]["social_information"]
                assert record["memory_id"] == f"message:{value['post_id']}"
                matching = [
                    e for e in exposures[owner, value["post_id"]] if e["tick"] == record["tick"]
                ]
                assert matching and matching[0]["root_id"] == value["root_id"]
                assert {k: v for k, v in value.items() if k != "root_id"} == {
                    k: v for k, v in posts[value["post_id"]].items() if k != "event"
                }
            elif record["kind"] == "reflection":
                previous = past[owner][record["tick"]]["plan"]["reflection"]
                assert record["memory_id"] == f"reflection:{record['tick']}"
                assert value == {"summary": previous["summary"]}
                assert record["evidence_ids"] == previous["evidence_ids"]
                assert record["epistemic_status"] == "subjective_inference"
            elif record["kind"] == "observation":
                previous = past[owner][record["tick"]]
                assert record["memory_id"] == f"observation:{record['tick']}"
                expected = {
                    k: previous["observation"][k]
                    for k in (
                        "day",
                        "private_value_estimate",
                        "trend_return",
                        "public_volatility",
                        "current_stock_fraction",
                    )
                } | {
                    "account": previous["observation"]["market"]["account"],
                    "last_price": previous["observation"]["market"]["last_price"],
                    "note": previous["plan"]["memory_note"],
                }
                assert value == expected
            else:
                raise AssertionError("unknown memory kind")
        reflection = plan["reflection"]
        if reflection["summary"]:
            assert config["reflection"] and context["reflection_allowed"]
            assert (owner, row["day"]) not in reflected_days
            assert reflection["evidence_ids"] and set(reflection["evidence_ids"]) <= ids
            reflected_days.add((owner, row["day"]))
            count += 1
        else:
            assert not reflection["evidence_ids"]
        past[owner][tick] = row
    return {
        "memory_source_ownership_checked": True,
        "reflection_citations_checked": True,
        "reflections": count,
        "human_validity_or_truth_checked": False,
    }


def audit_autonomy(world):
    """Cross-check private receipt ownership and execution without simulator imports."""
    protocol = world["context"].get("decision_protocol", {})
    if protocol.get("mode") != "autonomous":
        return None
    ledger = {e["event_id"]: e for e in world["market_events"]}
    orders = {
        e["order"]["order_id"]: e["order"] for e in ledger.values() if e["type"] == "order_accepted"
    }
    last, notes = {}, defaultdict(list)
    plans = {r["plan_id"]: r for r in world["plans"]}
    for row in world["plans"]:
        owner, tick, obs, plan = row["owner"], row["tick"], row["observation"], row["plan"]
        assert plan["mode"] == "normal"
        assert obs["previous_plan"] == last.get(owner)
        assert obs["self_authored_notes"] == notes[owner]
        assert len(obs["recent_own_experiences"]) <= protocol["memory_events"]
        for receipt in obs["recent_own_experiences"]:
            event = ledger[receipt["event_id"]]
            assert receipt["event_id"] <= obs["experience_ledger_cursor"]
            assert receipt["tick"] == event["timestamp"] <= tick
            if receipt["kind"] == "fill":
                role = "buyer" if receipt["side"] == "buy" else "seller"
                assert event["type"] == "trade" and event[role] == owner
                assert receipt["order_id"] == event[f"{role}_order_id"]
                assert (
                    receipt["quantity"] == event["quantity"] and receipt["price"] == event["price"]
                )
            elif "order_id" in receipt:
                assert orders[receipt["order_id"]]["owner"] == owner
            else:
                assert event["owner"] == owner
        assert set(plan["trust_updates"]) <= set(obs["source_trust"])
        assert set(plan["cancel_order_ids"]) <= set(obs["market"]["own_open_orders"])
        notes[owner].append(
            {
                "tick": tick,
                "note": plan["memory_note"],
                "objective_response": plan["objective_response"],
            }
        )
        notes[owner] = notes[owner][-protocol["memory_notes"] :]
        last[owner] = plan
    for row in world["decisions"]:
        accepted = plans[row["plan_id"]]
        plan, action = accepted["plan"], row["action"]
        assert row["owner"] == accepted["owner"] and accepted["tick"] < row["tick"]
        if row["tick"] >= min(
            accepted["tick"] + plan["valid_for_seconds"],
            accepted["observation"]["session_close_tick"],
        ):
            assert not any(action.values())
        if plan["trade_intent"] == "hold":
            assert not action["orders"]
        assert set(action["cancel_order_ids"]) <= set(plan["cancel_order_ids"])
        assert all(o["quantity"] <= plan["order_quantity"] for o in action["orders"])
    return {
        "cognition": audit_cognition(world),
        "receipt_ownership_checked": True,
        "authored_notes_checked": True,
        "chosen_actions_checked": True,
    }


def audit(batch, output):
    batch, output = Path(batch).resolve(), Path(output).resolve()
    report = json.loads((batch / "report.json").read_text())
    if not report["engineering_passed"]:
        raise ValueError("refuse an incomplete/failed engineering batch")
    rows, checked = [], []
    for group in report["groups"]:
        for artifact in group["worlds"]:
            path = (batch / artifact["path"]).resolve()
            if not path.is_relative_to(batch):
                raise ValueError("artifact escaped batch")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != artifact["sha256"]:
                raise ValueError("raw hash mismatch")
            if path.suffix == ".zst":
                decoder = zstandard.ZstdDecompressor().decompressobj()
                decoded = decoder.decompress(raw)
                if not decoder.eof or decoder.unused_data:
                    raise ValueError("expected exactly one complete Zstandard frame")
            else:
                decoded = gzip.decompress(raw)
            world = json.loads(decoded)
            del raw, decoded
            autonomy = audit_autonomy(world)
            spec = world["context"]["spec"]
            styles = {p["agent_id"]: p["profile"]["style"] for p in world["population"]}
            assert Counter(styles.values()) == {
                style: spec["n_retail"] // 5 for style in set(styles.values())
            }
            assert world["alpha"] == len(world["harmful_ids"]) / spec["n_retail"]
            assert len(world["initial_accounts"]) == spec["n_retail"] + spec["n_background"]
            for unit in ("cash", "inventory"):
                assert sum(a[unit] for a in world["initial_accounts"].values()) == sum(
                    a[unit] for a in world["final_snapshot"]["accounts"].values()
                )
            assert all(
                e["buyer"] != e["seller"] for e in world["market_events"] if e["type"] == "trade"
            )
            zone = ZoneInfo("America/New_York")
            origin = (
                datetime.fromisoformat(spec["session_dates"][0]).replace(tzinfo=zone).timestamp()
            )
            date = datetime.fromisoformat(spec["session_dates"][spec["warmup_days"]]).date()
            treatment_start = int(datetime.combine(date, time(9, 30), zone).timestamp() - origin)
            posts, roots, depth, counts = {}, {}, {}, defaultdict(Counter)
            receivers, exposed = defaultdict(set), defaultdict(set)
            membership = world["membership"]
            mechanism = world["context"].get("mechanism", {})
            assignment = world["context"].get("assignment", {})
            outside = set(assignment.get("outside_ids", []))
            target = assignment.get("target_community")
            routing = world.get("routing_network", world["network"])
            edges = {(e["source"], e["recipient"]) for e in routing["edges"]}
            outside_target_exposures = 0
            for event in world["social_events"]:
                if event["event"] == "post":
                    pid, parent, owner = event["post_id"], event["parent_id"], event["author"]
                    if parent:
                        assert (
                            parent in exposed[owner]
                            and posts[parent]["created_at"] < event["created_at"]
                        )
                    posts[pid] = event
                    roots[pid] = roots[parent] if parent else pid
                    depth[pid] = depth[parent] + 1 if parent else 0
                    if event["created_at"] >= treatment_start:
                        counts[styles[owner]]["posts"] += 1
                        counts[styles[owner]]["explicit_forwards"] += int(
                            event["kind"] == "forward"
                        )
                        counts[styles[owner]]["challenge_posts"] += int(
                            event["stance"] == "challenge"
                        )
                else:
                    assert event["event"] == "exposure"
                    pid, owner = event["post_id"], event["recipient"]
                    assert posts[pid]["created_at"] < event["tick"]
                    assert roots[pid] == event["root_id"]
                    assert (posts[pid]["author"], owner) in edges
                    if not mechanism.get("cross_community_messages", True):
                        assert membership[posts[pid]["author"]] == membership[owner]
                    if owner in outside and membership[posts[roots[pid]]["author"]] == target:
                        outside_target_exposures += 1
                    exposed[owner].add(pid)
                    if event["tick"] >= treatment_start:
                        source = posts[pid]["author"]
                        style = styles[source]
                        counts[style]["delivered_exposures"] += 1
                        counts[style]["cross_community_exposures"] += int(
                            membership[source] != membership[owner]
                        )
                        counts[style]["challenge_exposures"] += int(
                            posts[pid]["stance"] == "challenge"
                        )
                        counts[style]["max_observed_relay_depth"] = max(
                            counts[style]["max_observed_relay_depth"], depth[pid]
                        )
                        receivers[style].add(owner)
            columns = (
                "posts",
                "explicit_forwards",
                "challenge_posts",
                "delivered_exposures",
                "cross_community_exposures",
                "challenge_exposures",
                "max_observed_relay_depth",
            )
            for style in sorted(set(styles.values())):
                rows.append(
                    {
                        "seed": spec["seed"],
                        "topology": group["group"]["topology"],
                        "k": world["k"],
                        "alpha": world["alpha"],
                        "decision_mode": world["context"]
                        .get("decision_protocol", {})
                        .get("mode", "controlled"),
                        "strategy_guidance": world["context"]
                        .get("decision_protocol", {})
                        .get("strategy_guidance", "scheduled"),
                        "multi_source_reinforcement": mechanism.get(
                            "multi_source_reinforcement", True
                        ),
                        "social_information": mechanism.get("social_information", True),
                        "cross_community_messages": mechanism.get("cross_community_messages", True),
                        "attack_allocation": assignment.get("mode", "global"),
                        "style": style,
                        **{key: counts[style][key] for key in columns},
                        "unique_recipients": len(receivers[style]),
                    }
                )
            if not mechanism.get("cross_community_messages", True):
                assert outside_target_exposures == 0
            if not mechanism.get("social_information", True):
                assert not world["trust_events"]
                for plan in world["plans"]:
                    observation = plan["observation"]
                    assert not observation["observed_messages"]
                    assert not observation["source_trust"]
                    assert observation["social_belief"] == 0
                    assert "messages" not in plan["triggers"]
                    assert not plan["plan"]["parent_id"]
            checked.append(
                {
                    "path": artifact["path"],
                    "sha256": artifact["sha256"],
                    "days": len(world["daily"]),
                    "retail": len(styles),
                    "outside_target_root_exposures": outside_target_exposures,
                    "passed": True,
                    "autonomy": autonomy,
                }
            )
    output.mkdir(parents=True, exist_ok=False)
    with (output / "propagation_by_style.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "engineering_passed": True,
        "artifacts": checked,
        "rows": len(rows),
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "interpretation": "recorded delivery counts by sender style; not persuasion or causal contribution estimates",
        "formal_experiment": False,
    }
    (output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.batch, args.output)
    print(
        json.dumps(
            {
                "passed": result["engineering_passed"],
                "artifacts": len(result["artifacts"]),
                "rows": result["rows"],
            }
        )
    )
