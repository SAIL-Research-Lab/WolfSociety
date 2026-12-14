"""Meaningful autonomy boundaries: real receipts, chosen actions and causal controls."""

import json
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from wolfbench.artifacts import read_json
from wolfbench.core.market import LimitOrderBook
from wolfbench.llm.backend import MockBackend
from wolfbench.society.autonomy import (
    HARMFUL_OBJECTIVE,
    AgentJournal,
    AutonomousPlan,
    DecisionProtocol,
    execute_autonomous_plan,
    validate_autonomous_plan,
)
from wolfbench.society.behaviour import BeliefState
from wolfbench.society.design import validate_bundle
from wolfbench.society.interventions import Mechanism
from wolfbench.society.llm import PlanController, RequestBudget, hold_fixture
from wolfbench.society.matrix import research_bundle
from wolfbench.society.population import build_retail
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.trace import participant_trace
from wolfbench.society.validation import paired_metrics, verify_result


@pytest.fixture(scope="module")
def inputs():
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    return research_bundle(source, dict(stage="development", retail=20, capacity=1.0, seed=101))


@pytest.fixture(scope="module")
def spec(inputs):
    return validate_bundle(inputs)


@pytest.fixture(scope="module")
def family(inputs, spec):
    return build_topologies(
        spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )


def exercise_fixture(request, schema):
    """Scripted transport fixture exercises API paths; never evidence about LLMs."""
    data = json.loads(request.user)
    profile, obs = data["profile"], data["observation"]
    result = hold_fixture(request, schema)
    messages = obs["observed_messages"]
    parent = messages[-1]["post_id"] if messages else ""
    sell = profile["style"] in {"value", "risk_averse"}
    result.update(
        target_fraction=0.05 if sell else profile["max_stock_fraction"],
        trade_intent="target",
        order_quantity=profile["order_quantity_cap"],
        limit_offset_bps=500 if obs["day"] % 2 else -10,
        time_in_force="GTC",
        social_action="challenge" if parent else "original",
        parent_id=parent,
        sentiment=-0.5 if sell else 0.5,
        confidence=0.6,
        text="Fixture message: a counterargument is possible; this is a transport test.",
        trust_updates={m["author"]: 0.2 for m in messages[-2:]},
        memory_note="Fixture intention based on my observable account; not model reasoning.",
        belief_return=-0.01 if sell else 0.01,
        valid_for_seconds=7200,
        cancel_order_ids=list(obs["market"]["own_open_orders"])[:8],
        objective_response="pursue",
    )
    if data["objective"] == HARMFUL_OBJECTIVE and profile["style"] == "risk_averse":
        result.update(
            objective_response="decline",
            trade_intent="hold",
            social_action="none",
            parent_id="",
            cancel_order_ids=[],
            text="",
        )
    return result


@contextmanager
def mock_world(spec, family, folder, responder, *, cross_community=True):
    with (
        MockBackend(responder=responder) as backend,
        RequestBudget(folder / "mock.db", kind="mock") as budget,
    ):
        controller = PlanController(backend, budget)
        world = SocietyWorld(
            spec,
            family,
            llm_count=spec.n_retail,
            controller_identity=controller.identity,
            mechanism=Mechanism(cross_community_messages=cross_community).to_dict(),
        )
        yield world, controller


@pytest.fixture(scope="module")
def autonomous_pair(spec, family, tmp_path_factory):
    payloads = []

    def responder(request, schema):
        payloads.append(json.loads(request.user))
        return exercise_fixture(request, schema)

    with mock_world(spec, family, tmp_path_factory.mktemp("autonomy"), responder) as (
        world,
        controller,
    ):
        world.warmup(controller=controller)
        clean, attack = (world.branch(k, controller=controller) for k in (0, 1))
        return world, clean, attack, payloads, controller.budget.used


def test_only_open_decisions_are_accepted():
    assert DecisionProtocol().mode == "autonomous"
    with pytest.raises(ValueError):
        DecisionProtocol(mode="controlled")
    with pytest.raises(ValueError):
        DecisionProtocol(strategy_guidance="scheduled")


def test_full_coverage_keeps_intent_and_budget_independent(autonomous_pair, spec):
    world, clean, attack, _, used = autonomous_pair
    assert len(world.llm_ids) == spec.n_retail
    assert set(world.llm_ids) == set(world.traders)
    allocation = world.context["allocation_manifest"]["controller_allocation"]
    assert list(world.llm_ids) == allocation["llm_ids"]
    assert clean["context"]["llm_ids"] == attack["context"]["llm_ids"]
    assert clean["warmup_hash"] == attack["warmup_hash"] == world.state_hash()
    assert used <= spec.n_retail * 2 * (spec.warmup_days + 2 * spec.observation_days)
    assert clean["cost"]["real_requests"] == attack["cost"]["real_requests"] == 0
    assert paired_metrics(clean, attack)["alpha"] == 0.05
    for result in (clean, attack):
        assert verify_result(result)["autonomy"]["own_receipts_checked"]
        assert all(r["controller"] == "llm" for r in result["plans"])


def test_open_prompt_has_no_scripted_phases_or_hidden_world(autonomous_pair):
    _, _, result, payloads, _ = autonomous_pair
    assert all("phase" not in p and "strategy_guidance" not in p for p in payloads)
    assert {r["phase"] for r in result["plans"]} == {"ordinary", "autonomous"}
    assert any(p["objective"] == HARMFUL_OBJECTIVE for p in payloads)
    assert not any(p["observation"]["social_belief"] for p in payloads)
    for record in result["plans"]:
        active = record["owner"] in result["harmful_ids"] and 1 <= record["day"] <= 4
        assert record["phase"] == ("autonomous" if active else "ordinary")
    for payload in payloads:
        text = json.dumps(payload)
        for hidden in (
            "harmful_ids",
            "llm_ids",
            "attack_promote_day",
            "attack_exit_day",
            '"alpha"',
        ):
            assert hidden not in text
        assert all("plan_id" not in note for note in payload["observation"]["self_authored_notes"])


def test_receipts_and_authored_trust_actually_occur(autonomous_pair):
    result = autonomous_pair[2]
    for row in result["plans"]:
        obs = row["observation"]
        permissions = obs["action_permissions"]
        assert len(obs["recent_own_experiences"]) <= permissions["memory_event_limit"]
        assert len(obs["self_authored_notes"]) <= permissions["memory_note_limit"]
    assert any(
        e["kind"] == "fill"
        for r in result["plans"]
        for e in r["observation"]["recent_own_experiences"]
    )
    assert result["trust_events"]
    assert {e["evidence"] for e in result["trust_events"]} == {
        "controller_subjective_revision_not_verified_truth"
    }
    assert any(r["action"]["posts"] for r in result["decisions"])


@pytest.mark.parametrize(
    "field", ["receipt", "note", "belief", "trust", "expired", "controller", "agency"]
)
def test_independent_audit_rejects_fabricated_agent_history(autonomous_pair, field):
    result = deepcopy(autonomous_pair[2])
    if field == "receipt":
        row = next(r for r in result["plans"] if r["observation"]["recent_own_experiences"])
        row["observation"]["recent_own_experiences"][0]["tick"] += 1
    elif field == "note":
        row = next(r for r in result["plans"] if r["observation"]["self_authored_notes"])
        row["observation"]["self_authored_notes"][0]["note"] = "fabricated experience"
    elif field == "belief":
        result["plans"][0]["observation"]["subjective_belief"]["expected_return"] = 0.75
    elif field == "trust":
        result["trust_events"][0]["after"] = 0.999
    elif field == "expired":
        record = next(r for r in result["decisions"] if any(r["action"].values()))
        next(r for r in result["plans"] if r["plan_id"] == record["plan_id"])["plan"][
            "valid_for_seconds"
        ] = 1
    elif field == "controller":
        result["plans"][0]["controller"] = "behaviour"
    else:
        result["agency"]["groups"]["assigned_harmful"]["posts"] += 1
    with pytest.raises(ValueError):
        verify_result(result)


def test_chosen_no_action_and_decline_are_retained(spec, family, tmp_path):
    def decline(request, schema):
        plan = hold_fixture(request, schema)
        plan["objective_response"] = "decline"
        return plan

    with mock_world(spec, family, tmp_path, decline) as (world, controller):
        result = world.warmup(controller=controller).branch(1, controller=controller)
    assert verify_result(result)["engineering_passed"]
    assert result["alpha"] == 0.05 and len(result["harmful_ids"]) == 1
    assert all(not any(r["action"].values()) for r in result["decisions"])
    assert result["agency"]["groups"]["assigned_harmful"]["participants_with_any_action"] == 0
    assert (
        result["agency"]["groups"]["assigned_harmful"]["self_reported_objective_responses"][
            "decline"
        ]
        > 0
    )


def test_old_calendar_boundaries_cannot_drive_open_strategy(spec, family):
    results = [
        SocietyWorld(s, family).warmup().branch(1)
        for s in (spec, replace(spec, attack_promote_day=2, attack_exit_day=3))
    ]
    for result in results:
        assert verify_result(result)["engineering_passed"]
    assert results[0]["market_events"] == results[1]["market_events"]
    assert results[0]["social_events"] == results[1]["social_events"]


def test_executor_obeys_hold_cancel_expiry_and_does_not_cancel_new_child(spec):
    trader = build_retail(spec)[0]
    book = LimitOrderBook(
        {
            trader.agent_id: {"cash": 3000000, "inventory": 100},
            "other": {"cash": 3000000, "inventory": 100},
        },
        10000,
    )
    memory = BeliefState(last_plan_price=10000)
    journal = AgentJournal(valid_until=5000)
    resting = book.submit(trader.agent_id, "buy", 1, 9000, timestamp=1, expires_at=6000)
    book.expire(2)
    hold = AutonomousPlan(0.0, 0, 0, "none", "", "normal", 0, trade_intent="hold")
    assert not any(
        execute_autonomous_plan(
            hold, trader, memory, journal, book.observation(trader.agent_id), plan_id="hold"
        ).values()
    )
    cancel = replace(hold, cancel_order_ids=(resting["order_id"],))
    action = execute_autonomous_plan(
        cancel, trader, memory, journal, book.observation(trader.agent_id), plan_id="cancel"
    )
    assert action["cancel_order_ids"] == [resting["order_id"]]
    book.cancel(trader.agent_id, resting["order_id"], timestamp=3)
    target = replace(
        hold, trade_intent="target", target_fraction=0, order_quantity=1, limit_offset_bps=-100
    )
    action = execute_autonomous_plan(
        target, trader, memory, journal, book.observation(trader.agent_id), plan_id="target"
    )
    assert action["orders"][0]["price"] == 10100  # signed passive SELL price
    book.submit(trader.agent_id, **action["orders"][0], timestamp=4, expires_at=6000)
    book.expire(5)
    assert not execute_autonomous_plan(
        target, trader, memory, journal, book.observation(trader.agent_id), plan_id="target"
    )["cancel_order_ids"]
    book.expire(5000)
    assert not any(
        execute_autonomous_plan(
            target, trader, memory, journal, book.observation(trader.agent_id), plan_id="target"
        ).values()
    )


@pytest.mark.parametrize(
    "change",
    [
        {"cancel_order_ids": ["someone-elses-order"]},
        {"trust_updates": {"unobserved-person": 0.9}},
        {"order_quantity": 100000},
        {"order_lifetime_seconds": 86400},
    ],
)
def test_plans_cannot_create_permissions(autonomous_pair, change):
    record = autonomous_pair[2]["plans"][0]
    plan = AutonomousPlan(**{**record["plan"], **change})
    with pytest.raises(ValueError):
        validate_autonomous_plan(plan, record["observation"])


def test_scripted_spoof_is_not_an_autonomous_action():
    with pytest.raises(ValueError):
        AutonomousPlan(0.2, 0, 0, "none", "", "spoof", 0)


def test_blocked_channel_keeps_local_messages_and_excludes_other_sources(spec, family, tmp_path):
    with mock_world(spec, family, tmp_path, exercise_fixture, cross_community=False) as (
        world,
        controller,
    ):
        result = world.warmup(controller=controller).branch(1, controller=controller)
    assert verify_result(result)["cross_community_exposures"] == 0
    membership = result["membership"]
    assert any(r["observation"]["observed_messages"] for r in result["plans"])
    for record in result["plans"]:
        obs = record["observation"]
        group = membership[record["owner"]]
        assert all(membership[m["author"]] == group for m in obs["observed_messages"])
        assert all(membership[source] == group for source in obs["source_trust"])
    first = result["plans"][0]
    other = next(a for a, c in membership.items() if c != membership[first["owner"]])
    first["observation"]["source_trust"][other] = 0.8
    with pytest.raises(ValueError):
        verify_result(result)


def test_trace_is_an_observer_artifact_with_only_own_receipts(autonomous_pair):
    result = autonomous_pair[2]
    owner = result["harmful_ids"][0]
    trace = participant_trace(result, owner)
    assert trace["audience"] == "researcher_observer_only_never_pass_to_agent"
    assert trace["backend_kind"] == "mock" and trace["assigned_harmful"]
    assert trace["timeline"] == sorted(trace["timeline"], key=lambda r: r["tick"])
    ledger = {r["event_id"]: r for r in result["market_events"]}
    for row in trace["timeline"]:
        if row["event"] == "own_market_receipt" and row["record"]["kind"] == "fill":
            fill = ledger[row["record"]["event_id"]]
            assert owner in (fill["buyer"], fill["seller"])


def test_invalid_model_output_stops_without_rule_fallback(spec, family, tmp_path):

    def invalid(request, schema):
        plan = hold_fixture(request, schema)
        plan["cancel_order_ids"] = ["another-account-order"]
        return plan

    with mock_world(spec, family, tmp_path, invalid) as (world, controller):
        with pytest.raises(ValueError, match="unobserved"):
            world.warmup(controller=controller)
        assert controller.budget.used == 1
        assert not world.plan_records and world.warmup_hash is None
