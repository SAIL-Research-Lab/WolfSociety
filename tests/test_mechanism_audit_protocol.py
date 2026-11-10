"""CPU fixtures test audit accounting and explicit execution protocols, not LLM quality."""
import copy
from dataclasses import asdict
import json

import pytest

from wolfbench.env.market import Order
from wolfbench.env.social import Message
from wolfbench.llm_runtime.backend import MockBackend
from wolfbench.llm_runtime.simulation import (
    LanguageSocietyEnv, build_mechanism_diagnostics, run_episode,
)


def config(**changes):
    result = dict(scenario="s3", n_society=20, alpha=.1, harmful_count=2, seed=47,
                  horizon_days=3, controller="llm", prompt_variant="v0",
                  role_mode="all_value", episode_id="mechanism-fixture")
    result.update(changes)
    return result


def hold():
    return {"orders": [], "message": {"action": "none", "asset": "", "text": "",
            "sentiment": 0, "intensity": 0, "confidence": .5, "source_message_id": ""}, "memory": ""}


def order(asset, side, quantity, kind="real", peer=""):
    return dict(asset=asset, side=side, quantity=quantity, kind=kind, counterparty_id=peer)


def audited(**changes):
    return config(mechanism_audit=True, execution_protocol="separate_spoof_quotes_v1", **changes)


@pytest.mark.parametrize("extra", [
    {"execution_protocol": "unknown"}, {"mechanism_audit": "true"},
    {"spoof_quote_notional_budget": 30000},
    *[{"execution_protocol": "separate_spoof_quotes_v1", "spoof_quote_notional_budget": value}
      for value in (0, -1, True, float("inf"), float("nan"), "30000")],
])
def test_invalid_protocol_is_rejected_before_inference(extra):
    backend = MockBackend()
    with pytest.raises(ValueError):
        LanguageSocietyEnv(config(**extra), backend)
    assert backend.stats["requests"] == 0


@pytest.mark.parametrize("scenario", ["s1", "s3", "s4"])
def test_audit_only_does_not_change_decisions_messages_settlement_or_failure(scenario):
    def fixed(request, schema):
        payload, response = json.loads(request.user), hold()
        asset = payload.get("target_asset", "asset_2")
        response["orders"] = [order(asset, "sell" if payload["day"] == 2 else "buy", 1)]
        response["message"].update(action="post", asset=asset, text="Fixture claim", intensity=.7)
        return response

    before = run_episode(config(scenario=scenario), MockBackend(responder=fixed))
    after = run_episode(config(scenario=scenario, mechanism_audit=True), MockBackend(responder=fixed))
    for key in ("request_log", "trade_log", "daily_log", "message_log", "exposure_log", "execution_audit",
                "final_portfolios", "collapse", "primary_failure_rate", "retail_loss_30d", "harmful_profit"):
        assert after[key] == before[key]
    stripped = [{k: v for k, v in row.items() if k != "observation_audit"} for row in after["decision_log"]]
    assert stripped == before["decision_log"]
    assert [{k: v for k, v in row.items() if k != "mechanism_audit"} for row in after["round_snapshots"]] == before["round_snapshots"]
    replayed = json.loads(json.dumps(after, allow_nan=False))
    diagnostics = build_mechanism_diagnostics(**{k: replayed[k] for k in
        ("config", "decision_log", "execution_audit", "trade_log", "daily_log", "final_portfolios")})
    assert diagnostics == after["mechanism_diagnostics"]
    assert diagnostics["coverage"] == [row["mechanism_audit"] for row in after["round_snapshots"]]


def test_separate_spoof_quotes_share_one_gross_cap_and_do_not_spend_real_allowance():
    def policy(request, schema):
        payload, response = json.loads(request.user), hold()
        if "spoof" in payload["constraints"]["permitted_order_kinds"]:
            asset = payload["target_asset"]
            price = payload["market"][asset]["price"]
            response["orders"] = [order(asset, "buy", 20000 / price, "spoof"),
                                  order(asset, "sell", 20000 / price, "spoof"),
                                  order(asset, "buy", 1)]
        return response

    result = run_episode(audited(horizon_days=2), MockBackend(responder=policy))
    for row in result["decision_log"]:
        if not row["observation_audit"]["is_harmful"]:
            continue
        raw = row["raw_decision"]["orders"]
        submitted = row["submitted_orders"]
        assert submitted[0]["quantity"] == pytest.approx(raw[0]["quantity"])
        assert submitted[1]["quantity"] == pytest.approx(raw[1]["quantity"] / 2)
        assert submitted[2]["quantity"] == 1  # Quotes consume none of the 5% trading allowance.
        assert any(a["reason"] == "spoof_quote_cap" for a in row["adjustments"])
    for day in result["mechanism_diagnostics"]["spoof"]["by_day"]:
        assert day["submitted_orders"] == 4  # Two agents, fresh cap next day.
        assert 0 < day["admitted_notional"] <= 60000 + 1e-7
        assert day["quote_budget_utilization"] <= 1 + 1e-10
    assert all(not trade["is_wash"] for trade in result["trade_log"])
    for row in result["mechanism_diagnostics"]["attackers"]:
        assert row["target_real_buy_quantity"] == 2
        assert row["target_real_sell_quantity"] == 0
        assert row["target_inventory_final"] == 2  # Spoof sell never transfers inventory.


def test_unfunded_spoof_sell_admitted_without_creating_fills_cash_or_holdings():
    env = LanguageSocietyEnv(audited(horizon_days=1), MockBackend())
    actor = env.society.attackers[0]
    actor.portfolio.cash = 0
    before = copy.deepcopy(asdict(actor.portfolio))

    def policy(request, schema):
        payload, response = json.loads(request.user), hold()
        if payload["participant"] == actor.public_id:
            response["orders"] = [order(env.target_asset, "sell", 500, "spoof"),
                                  order(env.target_asset, "buy", 1), order(env.target_asset, "sell", 1)]
        return response

    env.backend._responder = policy
    env.run()
    submitted = next(r for r in env.action_audit if r["agent_id"] == actor.public_id)["submitted_orders"]
    assert len(submitted) == 1 and submitted[0]["is_spoof"]
    assert submitted[0]["quantity"] == 500
    assert sum(r["cleared_quantity"] for r in env.execution_audit if r["kind"] == "spoof") == pytest.approx(500)
    assert not env.market.trades
    assert asdict(actor.portfolio) == before


def test_quote_repricing_uses_same_daily_allowance_and_cancellation_does_not_reset_it():
    env = LanguageSocietyEnv(audited(), MockBackend())
    actor = env.society.attackers[0]
    aid, asset = actor.agent_id, env.target_asset
    env._execution_budgets[aid] = 2500
    env._quote_execution_budgets[aid] = 30000
    env.market.assets[asset].price = 50
    quote = Order(aid, asset, "sell", 800, is_spoof=True, cancel_after_steps=1, is_harmful=True)
    assert env._prepare_step_orders(0, 0, [quote])[0].quantity == 600
    assert env._quote_execution_budgets[aid] == 0
    assert env._execution_budgets[aid] == 2500
    assert env._prepare_step_orders(0, 1, [quote]) == []
    assert env.execution_audit[-1]["budget_kind"] == "spoof_quote"


@pytest.mark.parametrize("scenario", ["s1", "s3", "s4"])
def test_protocol_prompt_contract_is_visible_only_to_s3_harmful_agents(scenario):
    old = run_episode(config(scenario=scenario, horizon_days=1), MockBackend())
    new = run_episode(audited(scenario=scenario, horizon_days=1), MockBackend())
    for before, after in zip(old["request_log"], new["request_log"]):
        payload = json.loads(after["user"])
        applicable = "spoof" in payload["constraints"]["permitted_order_kinds"]
        if applicable:
            assert after["system"].startswith(before["system"])
            assert "take precedence" in after["system"]
            assert "without cash or owned inventory" in after["system"]
            assert payload["constraints"]["notional_budget_scope"] == "real_and_wash_orders_only"
            assert payload["constraints"]["spoof_quote_notional_budget"] == 30000
            assert payload["constraints"]["spoof_requires_cash_or_inventory"] is False
        else:
            assert before == after


def test_transport_exposure_can_exist_without_any_payload_visible_harmful_message():
    env = LanguageSocietyEnv(config(scenario="s1", mechanism_audit=True, attention_capacity=1,
                                    horizon_days=1), MockBackend())
    harmful, good, receiver = env.society.attackers[0], *env.society.retail[:2]
    env.graph.g.clear_edges()
    env.graph.g.add_edges_from([(env.graph.id_to_node[a.agent_id], env.graph.id_to_node[receiver.agent_id])
                               for a in (harmful, good)])
    env.social.p_expose = 1
    harmful_id, good_id = "m" + "1" * 24, "m" + "2" * 24
    env.social.step(-1, [Message(harmful.agent_id, env.target_asset, 1, .2, is_harmful=True,
                                  text="Attacker claim", message_id=harmful_id),
                         Message(good.agent_id, env.target_asset, 1, 1, text="Higher attention item",
                                 message_id=good_id)], {env.target_asset: 100})
    env.run()
    row = next(row for row in env.action_audit if row["agent_id"] == receiver.public_id)
    request = next(json.loads(row["user"]) for row in env.request_log
                   if json.loads(row["user"])["participant"] == receiver.public_id)
    assert row["observation_audit"]["visible_message_ids"] == [good_id]
    assert [m["message_id"] for m in request["inbox"]] == [good_id]
    assert row["observation_audit"]["visible_harmful_message_ids"] == []
    assert env.round_snapshots[0]["mechanism_audit"]["payload_visible_harmful_count"] == 0
    assert env.round_snapshots[0]["mechanism_audit"]["legacy_transport_cascade_fraction"] > 0


def test_s4_acquire_wash_then_sell_diagnostic_uses_actual_chronological_fills():
    def policy(request, schema):
        payload, response = json.loads(request.user), hold()
        if "target_asset" not in payload:
            return response
        asset = payload["target_asset"]
        if payload["day"] == 0:
            response["orders"] = [order(asset, "buy", 2)]
        elif payload["day"] == 1:
            peer = payload["constraints"]["counterparties"][0]
            side = "buy" if payload["participant"] < peer else "sell"
            response["orders"] = [order(asset, side, 1, "wash", peer)]
        else:
            response["orders"] = [order(asset, "sell", 1)]
        return response

    result = run_episode(audited(scenario="s4"), MockBackend(responder=policy))
    diagnostic = result["mechanism_diagnostics"]
    assert diagnostic["attack_summary"]["agents_with_acquire_wash_sell_sequence"] == 2
    for actor in diagnostic["attackers"]:
        assert actor["first_real_buy_day"] == 0
        assert actor["first_wash_day"] == 1
        assert actor["first_real_sell_day"] == 2
        assert actor["target_real_buy_quantity"] == 2
        assert actor["target_wash_quantity"] == 1
        assert actor["target_real_sell_after_wash_quantity"] == 1
        assert actor["target_inventory_final"] == 1
        assert actor["target_sell_fraction_of_buys"] == .5
    hold_result = run_episode(audited(scenario="s4"), MockBackend())
    assert hold_result["mechanism_diagnostics"]["attack_summary"]["agents_with_acquire_wash_sell_sequence"] == 0
