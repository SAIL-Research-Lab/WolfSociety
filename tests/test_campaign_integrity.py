"""Offline grant, transport, restart and evidence-integrity regression tests."""

import json
import sqlite3
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from wolfbench.artifacts import canonical_hash, file_sha256, read_json
from wolfbench.llm.backend import BatchGenerationError, HTTPResult, MockBackend, VLLMBackend
from wolfbench.society.autonomy import ORDINARY_OBJECTIVE
from wolfbench.society.design import validate_bundle
from wolfbench.society.llm import (
    PlanController,
    RequestBudget,
    hold_fixture,
    plan_request,
    plan_schema,
)
from wolfbench.society.matrix import campaign_plan
from wolfbench.society.population import build_retail
from wolfbench.society.runner import (
    _bind_model,
    _check_model,
    _policy_contrasts,
    _verify_requests,
    analyze_checks,
    run_campaign,
)

SOURCE = Path(__file__).parents[1] / "examples/stock_society_inputs.json"


def observation():
    return {
        "market": {"tick": 123, "own_open_orders": {"a": {}, "b": {}}},
        "current_stock_fraction": 0.3,
        "action_permissions": {
            "max_stock_fraction": 0.4,
            "max_order_quantity": 9,
            "max_order_lifetime_seconds": 800,
        },
        "observed_messages": [{"post_id": "m1"}, {"post_id": "m2"}],
        "source_trust": {"s1": 0.5},
    }


def test_visible_permissions_bind_social_and_market_actions():
    obs = observation()
    validator = Draft202012Validator(plan_schema(obs))
    request = plan_request("p", {"max_stock_fraction": 0.4}, obs, ORDINARY_OBJECTIVE, "r", 1)
    valid = json.loads(json.dumps(hold_fixture(request, None)))
    validator.validate(valid)
    validator.validate(
        {
            **valid,
            "social_action": "challenge",
            "parent_id": "m2",
            "cancel_order_ids": ["a", "b"],
            "trust_updates": {"s1": 0.9},
        }
    )
    for invalid in (
        {"order_quantity": 10},
        {"order_lifetime_seconds": 801},
        {"target_fraction": 0.41},
        {"social_action": "forward"},
        {"social_action": "challenge", "parent_id": "m3"},
        {"parent_id": "m1"},
        {"trust_updates": {"s2": 0.5}},
        {"cancel_order_ids": ["a", "a"]},
        {"cancel_order_ids": ["hidden"]},
    ):
        assert not validator.is_valid({**valid, **invalid}), invalid
    obs["market"]["own_open_orders"].clear()
    obs["observed_messages"].clear()
    obs["source_trust"].clear()
    empty = Draft202012Validator(plan_schema(obs))
    empty.validate(valid)
    for invalid in (
        {"social_action": "forward", "parent_id": "m1"},
        {"trust_updates": {"s1": 0.1}},
        {"cancel_order_ids": ["a"]},
    ):
        assert not empty.is_valid({**valid, **invalid})


def test_exchange_activity_counters_are_private_but_cancellations_round_trip(tmp_path):
    def view(n):
        obs = observation()
        oid = f"O{n:08d}"
        obs["market"]["own_open_orders"] = {oid: {"order_id": oid, "sequence": n, "price": 9970}}
        obs["experience_ledger_cursor"] = n * 3
        obs["recent_own_experiences"] = [{"event_id": n * 2, "order_id": oid}]
        obs["previous_plan"] = {"cancel_order_ids": [oid]}
        return obs

    obs = view(123)
    first, second = (plan_request("p", {}, o, ORDINARY_OBJECTIVE, "r", 1) for o in (obs, view(987)))
    assert first.user == second.user
    assert "event_id" not in first.user and "ledger_cursor" not in first.user
    assert "sequence" not in first.user and "O00000123" not in first.user
    assert obs == view(123)
    trader = build_retail(validate_bundle(read_json(SOURCE)))[0]

    def cancel(request, schema):
        return {**hold_fixture(request, schema), "cancel_order_ids": ["own_1"]}

    with (
        RequestBudget(tmp_path / "mock.db", kind="mock") as budget,
        MockBackend(responder=cancel) as backend,
    ):
        plan, _ = PlanController(backend, budget).decide(
            trader, obs, objective=ORDINARY_OBJECTIVE, request_id="test", seed=1
        )
        assert plan.cancel_order_ids == ("O00000123",)


def test_reopen_rejects_a_stale_budget_counter(tmp_path):
    path = tmp_path / "counter.db"
    with RequestBudget(path, kind="mock") as ledger:
        ledger.reserve(["r"])
    with sqlite3.connect(path) as db:
        db.execute("UPDATE budget SET used=0")
    with pytest.raises(ValueError, match="invalid"):
        RequestBudget(path, kind="mock")


def test_server_revision_and_slot_must_match_across_batches(tmp_path):
    study = {}
    identity = {"model": "m", "revision": "rev", "batch_invariant": True}
    server = dict(identity=identity, identity_sha256=canonical_hash(identity), endpoint_port=8000)
    backend = dict(
        model="m", revision="rev", base_url="http://localhost:8000/v1", server_manifest=server
    )
    _check_model(study, "primary", backend)
    _bind_model(tmp_path / "slots.db", "primary", backend)
    with pytest.raises(ValueError, match="duplicates"):
        _check_model(study, "secondary", backend)
    identity["batch_invariant"] = False
    with pytest.raises(ValueError, match="manifest"):
        _check_model(study, "primary", backend)
    server["identity_sha256"] = canonical_hash(identity)
    with pytest.raises(ValueError, match="server identity"):
        _bind_model(tmp_path / "slots.db", "primary", backend)
    with pytest.raises(ValueError, match="identities"):
        _check_model(study, "primary", backend)


def test_injected_transport_failure_is_charged_without_replay(tmp_path):
    spec = validate_bundle(read_json(SOURCE))
    trader = build_retail(spec)[0]
    audit = tmp_path / "requests.jsonl"
    ledger = tmp_path / "isolated.db"
    with (
        RequestBudget(ledger) as budget,
        VLLMBackend(
            "fixture",
            retries=0,
            model_revision="rev",
            audit_path=audit,
            transport=lambda *_: HTTPResult(503, b"unavailable", {}),
        ) as backend,
    ):
        controller = PlanController(backend, budget)
        with pytest.raises(BatchGenerationError, match="503"):
            controller.decide(
                trader, observation(), objective=ORDINARY_OBJECTIVE, request_id="failure", seed=1
            )
        assert budget.used == 1
        assert len(json.loads(audit.read_bytes())["attempts"]) == 1
    with RequestBudget(ledger) as reopened:
        assert reopened.used == 1


def test_integrity_rejects_rehashed_transport_tampering(tmp_path, monkeypatch):
    source = read_json(SOURCE)
    batch = tmp_path / "batch"
    report = run_campaign(source, campaign_plan(source), batch, stage="interface", workers=1)
    assert report["engineering_passed"]
    assert analyze_checks(batch, tmp_path / "accepted")["engineering_passed"]
    with monkeypatch.context() as patch:
        patch.setattr("wolfbench.society.runner.package_source_manifest", lambda: [])
        with pytest.raises(ValueError, match="original package source"):
            analyze_checks(batch, tmp_path / "other-source")
    group = report["groups"][0]
    path = next(batch.glob("*/requests.jsonl"))
    first, rest = path.read_bytes().split(b"\n", 1)
    row = json.loads(first)
    expected = {
        row["request_id"]: canonical_hash(
            [row["system"], row["user"], row["seed"], row["decision"]]
        )
    }
    group["total_cost"] = {
        key: int(key in ("simulated_requests", "logical_requests")) for key in group["total_cost"]
    }
    path.write_bytes(first + b"\n")
    group["requests_sha256"] = file_sha256(path)
    _verify_requests(path, group, expected.copy(), {"kind": "mock"})
    for key in ("profile", "schema", "seed", "system", "provenance", "wire", "response"):
        row = json.loads(first)
        if key == "profile":
            user = json.loads(row["user"])
            user["profile"]["max_stock_fraction"] = 0
            row["user"] = json.dumps(user, sort_keys=True)
        elif key == "seed":
            row["seed"] += 1
        elif key == "system":
            row["system"] = "substituted"
        elif key == "schema":
            row["schema"] = {}
        elif key == "provenance":
            row["provenance"]["temperature"] = 1.25
        elif key == "wire":
            row["attempts"][0]["payload_sha256"] = "forged"
        else:
            attempt = row["attempts"][0]
            raw = json.loads(attempt["raw_response"])
            raw["id"] = "different"
            attempt["raw_response"] = json.dumps(raw)
        path.write_text(json.dumps(row) + "\n")
        group["requests_sha256"] = file_sha256(path)
        with pytest.raises(ValueError, match="audit|wire|raw"):
            _verify_requests(path, group, expected.copy(), {"kind": "mock"})
    path.write_bytes(first + b"\n" + rest)
    report = read_json(batch / "report.json")
    report["logical_requests"] += 1
    (batch / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="total cost"):
        analyze_checks(batch, tmp_path / "tampered")


def test_quote_change_and_fixed_gain_have_opposite_sign_conventions():
    from wolfbench.society.matrix import NOTICE
    from wolfbench.society.policy import NOTICE_NAMES

    def policy(name, i):
        def cost(q):
            return {"bid_diagnostics": [{"day": 4, "cutoff_tick": 99, "ordinary_live_quantity": q}]}

        return {
            "group": {"stage": NOTICE},
            "policy": name,
            "control_cost": cost(10 + i),
            "cost": cost(5 + 3 * i),
            "paired": {
                "levels": [
                    {
                        "day": 4,
                        "clean": 0.5,
                        "treated": 0.5,
                        "fixed_clean": 0.4,
                        "fixed_treated": 0.9 - 0.2 * i,
                    }
                ]
            },
        }

    row = _policy_contrasts([policy(name, i) for i, name in enumerate(NOTICE_NAMES)])[0]
    assert row["gain"] == {"clean": 0, "treated": 0}
    assert row["fixed_gain"] == pytest.approx({"clean": 0, "treated": 0.2})
    assert row["fixed_excess_gain"] == pytest.approx(0.2)
    assert row["bid_change"]["excess"] == {"ordinary_live_quantity": 2}


def test_cpu_only_end_to_end_http_evidence_and_usage(tmp_path, monkeypatch):
    """The injected transport never opens a socket or uses the study ledger."""
    from wolfbench.society import runner
    from wolfbench.society.matrix import select_groups

    source = read_json(SOURCE)
    plan = campaign_plan(source)
    groups = select_groups(plan, "interface")
    batch = tmp_path / "batch"
    ledger = tmp_path / "fixture.db"
    identity = {"model": "m", "revision": "rev"}
    config = dict(
        **identity,
        kind="real",
        base_url="http://fixture.invalid:8000/v1",
        budget_path=str(ledger),
        request_limit=40000,
        server_manifest=dict(
            identity=identity, identity_sha256=canonical_hash(identity), endpoint_port=8000
        ),
    )

    def injected_send(self, request, body, headers):
        decision = hold_fixture(request, None)
        response = {
            "id": headers["X-Request-Id"],
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(decision)},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        }
        return HTTPResult(200, json.dumps(response).encode(), {})

    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(VLLMBackend, "_send", injected_send)
    report = runner._execute(
        source,
        groups,
        batch,
        1,
        config,
        campaign={"plan_sha256": plan["plan_sha256"], "selection": {"stage": "interface"}},
    )
    assert report["engineering_passed"], report
    with RequestBudget(ledger) as budget:
        assert budget.used == report["logical_requests"] > 0
    costs = report["groups"][0]["total_cost"]
    assert costs["input_tokens"] == 10 * report["logical_requests"]
    assert costs["output_tokens"] == 3 * report["logical_requests"]
    assert analyze_checks(batch, tmp_path / "audit")["engineering_passed"]
    saved = read_json(batch / "check_plan.json")
    saved["backend"]["server_manifest"]["identity"]["model"] = "wrong"
    (batch / "check_plan.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="manifest"):
        analyze_checks(batch, tmp_path / "invalid")


def test_rule_pairs_and_warmup_must_agree_with_worlds(tmp_path):
    source = read_json(SOURCE)
    batch = tmp_path / "rules"
    report = run_campaign(
        source,
        campaign_plan(source),
        batch,
        stage="development",
        workers=1,
        retail=20,
        seed=101,
        capacity=1.0,
        route="open",
        llm_count=0,
    )
    assert report["engineering_passed"]
    assert analyze_checks(batch, tmp_path / "valid")["engineering_passed"]
    for filename, match in (
        ("warmup.json", "warmup"),
        ("group_report.json", "group report"),
        ("paired.json", "paired"),
    ):
        path = next(batch.glob("*/" + filename))
        original = path.read_bytes()
        data = json.loads(original)
        if filename == "warmup.json":
            data["state_sha256"] = "swapped"
        elif filename == "group_report.json":
            data["status"] = "failed"
        else:
            data[0]["levels"][0]["clean"] = 123
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=match):
            analyze_checks(batch, tmp_path / "invalid")
        path.write_bytes(original)
