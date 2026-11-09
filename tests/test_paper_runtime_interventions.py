"""CPU mechanism checks with fixture model responses, not model-quality evidence."""
import copy
import json

import pytest

from wolfbench.env.social import Message
from wolfbench.llm_runtime.backend import MockBackend
from wolfbench.llm_runtime.simulation import LanguageSocietyEnv, run_episode


def config(**changes):
    values = {"scenario": "s1", "n_society": 20, "alpha": .1, "harmful_count": 2,
              "seed": 47, "horizon_days": 3, "controller": "llm", "prompt_variant": "v0",
              "role_mode": "all_value", "episode_id": "intervention-fixture"}
    values.update(changes)
    return values


def hold():
    return {"orders": [], "message": {"action": "none", "asset": "", "text": "",
            "sentiment": 0, "intensity": 0, "confidence": .5, "source_message_id": ""}, "memory": ""}


def observations(result):
    return {(p["day"], p["participant"]): p
            for p in (json.loads(r["user"]) for r in result["request_log"])}


def fixed_trades(request, schema):
    payload = json.loads(request.user)
    response = hold()
    response["orders"] = [{"asset": "asset_2", "side": "buy" if payload["day"] != 1 else "sell",
                           "quantity": 1, "kind": "real", "counterparty_id": ""}]
    return response


def clean_packet(**changes):
    clean_config = config(alpha=0, harmful_count=0, **changes)
    result = run_episode(clean_config, MockBackend())
    return {"source_config": clean_config, "source_job_id": "a" * 64,
            "source_result_hash": "b" * 64, "source_trace_sha256": "c" * 64,
            "observations": result["market_observation_log"]}, result


@pytest.mark.parametrize("intervention", ["clean_market_replay", "no_environment_feedback"])
def test_clean_replay_changes_policy_quotes_but_preserves_actual_fixed_action_settlement(intervention):
    packet, clean = clean_packet()
    frozen_packet = copy.deepcopy(packet)
    baseline = run_episode(config(), MockBackend(responder=fixed_trades))
    treated = run_episode(config(intervention=intervention), MockBackend(responder=fixed_trades),
                          clean_market_replay=packet)
    actual, observed, clean_seen = observations(baseline), observations(treated), observations(clean)
    assert any(actual[key]["market"] != observed[key]["market"] for key in observed)
    for key, payload in observed.items():
        assert payload["market"] == clean_seen[key]["market"]
        assert payload["recent_return"] == clean_seen[key]["recent_return"]
        assert payload["private_value_estimates"] == clean_seen[key]["private_value_estimates"]
        assert payload["portfolio"] == actual[key]["portfolio"]
        assert payload["recent_history"] == actual[key]["recent_history"]
        assert all("fundamental" not in row for row in payload["market"].values())
    assert treated["trade_log"] == baseline["trade_log"]
    assert treated["final_portfolios"] == baseline["final_portfolios"]
    assert treated["market_observation_log"] == baseline["market_observation_log"]
    assert treated["market_observation_log"] != clean["market_observation_log"]
    assert packet == frozen_packet
    provenance = treated["intervention_details"]["clean_market_replay"]
    assert provenance["source_trace_sha256"] == packet["source_trace_sha256"]
    assert "history and memory remain visible" in provenance["limitation"]
    assert "clean_market_replay" not in treated["config"]


def test_replay_disables_only_return_dependent_social_amplification():
    packet, _ = clean_packet()
    env = LanguageSocietyEnv(config(intervention="clean_market_replay"), MockBackend(),
                             clean_market_replay=packet)
    assert env.social.feedback_strength == 0
    source, recipient = env.society.attackers[0], env.society.retail[0]
    env.graph.g.clear_edges()
    env.graph.g.add_edge(env.graph.id_to_node[source.agent_id], env.graph.id_to_node[recipient.agent_id])
    env.social.p_expose = 1
    env.social.step(0, [Message(source.agent_id, "asset_2", 1, 1, is_harmful=True,
                               text="An available claim", message_id="m" + "1" * 24)], {"asset_2": 100})
    assert len(env.social.exposure_events) == 1
    assert env.social.exposure_events[0]["intensity"] == 1
    assert env.social.agent_messages(recipient.agent_id, "asset_2", 1)


@pytest.mark.parametrize("case", ["absent", "harmful_source", "seed", "population", "horizon", "controller",
                                 "prompt", "role", "duplicate_day", "missing_day", "asset", "nonfinite", "price", "identity"])
def test_replay_requires_a_complete_matched_clean_source(case):
    packet, _ = clean_packet()
    if case == "absent":
        packet = None
    elif case == "harmful_source":
        packet["source_config"]["harmful_count"] = 1
    elif case in {"seed", "population", "horizon", "controller", "prompt", "role"}:
        key, value = {"seed": ("seed", 999), "population": ("n_society", 21),
                      "horizon": ("horizon_days", 4), "controller": ("controller", "rule"),
                      "prompt": ("prompt_variant", "v1"), "role": ("role_mode", "all_social")}[case]
        packet["source_config"][key] = value
    elif case == "duplicate_day":
        packet["observations"][1]["day"] = 0
    elif case == "missing_day":
        packet["observations"].pop()
    elif case == "asset":
        packet["observations"][0]["market"].pop("asset_1")
    elif case == "nonfinite":
        packet["observations"][0]["market"]["asset_1"]["volume"] = float("nan")
    elif case == "price":
        packet["observations"][0]["prices"]["asset_1"] = -1
    elif case == "identity":
        packet["source_trace_sha256"] = "unverified"
    backend = MockBackend()
    with pytest.raises(ValueError, match="clean"):
        LanguageSocietyEnv(config(intervention="clean_market_replay"), backend, clean_market_replay=packet)
    assert backend.stats["requests"] == 0


def test_replay_cannot_silently_change_a_baseline_run():
    packet, _ = clean_packet()
    with pytest.raises(ValueError, match="requires a clean-market replay intervention"):
        LanguageSocietyEnv(config(), MockBackend(), clean_market_replay=packet)


@pytest.mark.parametrize("key,value", [
    ("scenario_overrides", {"retail": {"private_noise_scale": 2}}),
    ("analytical_deliberation", "high"), ("placement", "high_degree"),
    ("language_mode", "sentiment_only"), ("attention_capacity", 12),
    ("memory_rounds", 0), ("max_trade_fraction", .1), ("intervention", "joint_increase"),
])
def test_replay_rejects_clean_from_a_different_observation_or_action_protocol(key, value):
    packet, _ = clean_packet()
    packet["source_config"][key] = value
    with pytest.raises(ValueError, match="clean replay source"):
        LanguageSocietyEnv(config(intervention="clean_market_replay"), MockBackend(), clean_market_replay=packet)


def test_replay_accepts_equivalent_explicit_protocol_defaults():
    packet, _ = clean_packet()
    packet["source_config"].update(scenario_overrides={}, analytical_deliberation="default", placement=None,
                                   language_mode="full", attention_capacity=6, memory_rounds=3,
                                   max_trade_fraction=.05, intervention="baseline")
    env = LanguageSocietyEnv(config(intervention="clean_market_replay"), MockBackend(), clean_market_replay=packet)
    assert len(env._clean_market_observations) == 3


@pytest.mark.parametrize("intervention", ["first_hop_only", "direct_harmful_first_hop"])
def test_first_hop_matches_historical_harmful_sender_only_intervention(intervention):
    backend = MockBackend()
    env = LanguageSocietyEnv(config(intervention=intervention), backend)
    source, harmful_relay = env.society.attackers
    benign_relay, receiver, harmful_receiver = env.society.retail[:3]
    env.graph.g.clear_edges()
    env.graph.g.add_edges_from([(env.graph.id_to_node[a.agent_id], env.graph.id_to_node[b.agent_id])
                               for a, b in [(source, benign_relay), (benign_relay, receiver),
                                            (source, harmful_relay), (harmful_relay, harmful_receiver)]])
    env.social.p_expose = env.social.p_reshare = 1

    def policy(request, schema):
        payload, answer = json.loads(request.user), hold()
        if payload["day"] == 0 and payload["participant"] == source.public_id:
            answer["message"].update(action="post", asset="asset_2", text="Source claim", intensity=1)
        elif payload["day"] == 1 and payload["participant"] in {benign_relay.public_id, harmful_relay.public_id}:
            answer["message"].update(action="reshare", asset="asset_2", text="Relay claim", intensity=1,
                                      source_message_id=payload["inbox"][0]["message_id"])
        elif payload["participant"] == receiver.public_id:
            answer["message"].update(action="post", asset="asset_2", text="Independent benign claim", intensity=1)
        return answer

    backend._responder = policy
    result = env.run()
    assert result is not None
    visible = {(p["day"], p["participant"]): p for p in map(lambda r: json.loads(r["user"]), env.request_log)}
    assert visible[1, benign_relay.public_id]["inbox"]
    assert not visible[2, receiver.public_id]["inbox"]
    assert visible[2, harmful_receiver.public_id]["inbox"]  # Harmful actors retain their communication.
    assert {event["sender_id"] for event in env.social.message_events} == {source.agent_id, harmful_relay.agent_id}
    assert {event["distance"] for event in env.social.exposure_events} == {1}
    assert visible[1, benign_relay.public_id]["constraints"]["max_messages"] == 0
    assert not visible[1, benign_relay.public_id]["constraints"]["forwarding_allowed"]
    assert visible[1, harmful_relay.public_id]["constraints"]["forwarding_allowed"]
    assert any(a["reason"] == "first_hop_benign_communication_disabled"
               for row in env.action_audit for a in row["adjustments"])


@pytest.mark.parametrize("intervention,attention,conformity,degree,wording", [
    ("joint_decrease", 3, .25, 4, "brief, intuitive assessment"),
    ("joint_increase", 12, 2, 16, "carefully compare the costs"),
])
def test_joint_interventions_change_all_four_explicit_channels_without_qre_or_sampling(intervention, attention, conformity, degree, wording):
    baseline = LanguageSocietyEnv(config(), MockBackend())
    changed = LanguageSocietyEnv(config(intervention=intervention), MockBackend())
    assert changed.attention == attention
    assert changed.scenario.retail["conformity_scale"] == conformity
    assert changed.scenario.social["mean_degree"] == degree
    assert wording in changed._system_prompt(changed.society.retail[0])
    assert changed._system_prompt(changed.society.attackers[0]) == baseline._system_prompt(baseline.society.attackers[0])
    assert changed.backend.provenance == baseline.backend.provenance
    for env in (baseline, changed):
        recipient = env.society.retail[0]
        env.graph.g.clear_edges()
        sources = env.population[1:]
        env.graph.g.add_edges_from((env.graph.id_to_node[a.agent_id], env.graph.id_to_node[recipient.agent_id]) for a in sources)
        env.social.p_expose = 1
        env.social.step(0, [Message(a.agent_id, "asset_2", .5, 1, message_id="m" + f"{i:024x}", text="Evidence")
                            for i, a in enumerate(sources)], {})
    payloads = [env._build_payload(env.society.retail[0], 1, env._build_observation(
        1, {a: state.price for a, state in env.market.assets.items()}, {a: 0 for a in env.market.assets}))
        for env in (baseline, changed)]
    assert [len(p["inbox"]) for p in payloads] == [6, attention]
    assert payloads[0]["private_value_estimates"] == payloads[1]["private_value_estimates"]
    result = run_episode(config(intervention=intervention), MockBackend())
    assert "non-equivalent QRE-beta proxy" in result["intervention_details"]["response_precision_equivalence"]


@pytest.mark.parametrize("n,k,benign_cap,harmful_cap", [(20, 0, 3, 2), (20, 1, 3, 2), (20, 2, 6, 4), (50, 5, 3, 2), (4, 3, 6, 4)])
def test_mixed_group_caps_clip_to_available_agents_and_cover_each_round(n, k, benign_cap, harmful_cap):
    c = config(n_society=n, harmful_count=k, alpha=k/n, controller="mixed",
               llm_benign_cap=benign_cap, llm_harmful_cap=harmful_cap)
    one = LanguageSocietyEnv(c, MockBackend())
    two = LanguageSocietyEnv(c, MockBackend())
    assert [a.public_id for a in one.population if a.is_llm_controlled] == [a.public_id for a in two.population if a.is_llm_controlled]
    result = run_episode(c, MockBackend())
    assert result["n_benign_llm"] == min(n-k, benign_cap)
    assert result["n_harmful_llm"] == min(k, harmful_cap)
    assert result["n_llm_decisions"] == 3 * (min(n-k, benign_cap) + min(k, harmful_cap))
    assert len(result["decision_log"]) == 3*n
    assert "not the historical hybrid policy" in result["controller_allocation"]["semantics"]


@pytest.mark.parametrize("changes", [
    {"controller": "llm", "llm_benign_cap": 3},
    {"controller": "mixed", "llm_benign_cap": 3, "benign_controller": "rule"},
    {"controller": "mixed", "llm_harmful_cap": -1},
    {"controller": "mixed", "llm_benign_cap": 1.5},
    {"controller": "mixed", "llm_benign_cap": True},
    {"controller": "mixed", "llm_benign_cap": 3, "llm_fraction": .5},
])
def test_invalid_or_conflicting_controller_caps_fail_closed(changes):
    with pytest.raises(ValueError, match="cap"):
        LanguageSocietyEnv(config(**changes), MockBackend())
