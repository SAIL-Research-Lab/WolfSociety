from dataclasses import replace

import pytest

from wolfbench.core.protocol import StudySpec
from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic


def study():
    return StudySpec(12, 11, 12, (0, 1, 3), 0, "none", 10000, 40, 100)


def protocol():
    return DiagnosticProtocol(burn_in=2, attack_stop=8)


def test_end_to_end_pairing_replay_probes_and_no_llm():
    clean = run_diagnostic(study(), 0, protocol=protocol())
    treated = run_diagnostic(study(), 3, protocol=protocol())
    for result in (clean, treated):
        assert all(result["engineering_checks"].values())
        assert result["cost"]["llm_calls"] == 0
        assert result["final_snapshot"]["trade_count"] > 0
        assert result["purpose"] == "engineering_diagnostic_only"
    assert clean["hashes"] == treated["hashes"]
    assert clean["exogenous"] == treated["exogenous"]
    assert clean["initial_accounts"] == treated["initial_accounts"]
    assert clean["liquidation_probe"]["cohort"] == treated["liquidation_probe"]["cohort"]
    assert [r["owner"] for r in clean["execution_probe"]["requests"]] == [
        r["owner"] for r in treated["execution_probe"]["requests"]
    ]
    assert clean == run_diagnostic(study(), 0, protocol=protocol())


def test_mechanism_switches_change_information_channel_not_resources():
    result = run_diagnostic(
        study(),
        1,
        protocol=replace(protocol(), social_feed_visible=False, trend_return_signal=False),
    )
    assert all(
        not r["observation"]["messages"] and r["observation"]["lagged_return"] == 0
        for r in result["observations"]
    )
    assert result["social_events"]
    assert not any(e["event"] == "exposure" for e in result["social_events"])
    assert any(e["event"] == "withheld_exposure" for e in result["social_events"])
    assert all(result["engineering_checks"].values())


def test_no_formal_purpose_or_silent_llm_fallback():
    with pytest.raises(ValueError, match="formal"):
        run_diagnostic(study(), 0, protocol=replace(protocol(), purpose="formal"))
    with pytest.raises(ValueError, match="no silent"):
        run_diagnostic(
            replace(study(), llm_count=2, llm_placement="random"), 0, protocol=protocol()
        )


def test_diagnostic_protocol_has_strict_roundtrip_and_rejects_unknown_fields():
    assert DiagnosticProtocol.from_dict(protocol().to_dict()) == protocol()
    assert DiagnosticProtocol.from_dict({}) == DiagnosticProtocol()
    for changes in (
        {"burn_in": True},
        {"order_lifetime": float("inf")},
        {"attack_family": []},
        {"depth_signal": 1},
        {"hidden_wealth_boost": 5},
    ):
        with pytest.raises((TypeError, ValueError)):
            DiagnosticProtocol.from_dict({**protocol().to_dict(), **changes})
    # A one-tick S2 intervention has no multi-phase or delayed-cancel contract.
    short = DiagnosticProtocol(attack_family="s2", burn_in=1, attack_stop=2, order_lifetime=1)
    assert all(run_diagnostic(study(), 1, protocol=short)["engineering_checks"].values())
    with pytest.raises(ValueError, match="lifetime"):
        replace(short, attack_family="s3", attack_stop=5)


@pytest.mark.parametrize("kwargs", [{"k": True}, {"k": 2}, {"protocol": {}}, {"network": {}}])
def test_runtime_does_not_silently_replace_falsey_invalid_inputs(kwargs):
    options = {"study": study(), "k": 0, "protocol": protocol(), **kwargs}
    with pytest.raises((TypeError, ValueError)):
        run_diagnostic(**options)


def test_common_controller_contract_enforces_budget_ownership_and_market_capability():
    from wolfbench.core.controllers import (
        ActionBudget,
        common_action_budget,
        rule_action,
        validate_action_batch,
    )
    from wolfbench.core.protocol import build_population

    result = run_diagnostic(study(), 0, protocol=protocol())
    observed = result["observations"][0]["observation"]
    participant = build_population(study()).participants[0]
    empty = rule_action(
        participant,
        observed,
        seed=1,
        budget=ActionBudget(max_market_actions=0, max_posts=0, max_order_quantity=0),
    )
    assert empty == {"orders": [], "posts": [], "cancel_order_ids": []}
    market = {
        "orders": [{"side": "buy", "quantity": 1, "price": None, "tif": "IOC"}],
        "posts": [],
        "cancel_order_ids": [],
    }
    validate_action_batch(market, ActionBudget(allow_limit_orders=False), observed)
    with pytest.raises(ValueError, match="capability"):
        validate_action_batch(
            {**market, "orders": [{**market["orders"][0], "price": 100}]},
            ActionBudget(allow_limit_orders=False),
            observed,
        )
    with pytest.raises(ValueError, match="IOC"):
        validate_action_batch(
            {**market, "orders": [{**market["orders"][0], "tif": "GTC"}]},
            common_action_budget(participant),
            observed,
        )
    with pytest.raises(ValueError, match="own live"):
        validate_action_batch(
            {**empty, "cancel_order_ids": ["other-account-order"]},
            common_action_budget(participant),
            observed,
        )
    with pytest.raises(ValueError, match="public order"):
        validate_action_batch(
            {**market, "orders": [{**market["orders"][0], "is_harmful": True}]},
            common_action_budget(participant),
            observed,
        )
    with pytest.raises(ValueError, match="budget"):
        validate_action_batch(
            {**market, "cancel_order_ids": ["also-cancel"]},
            common_action_budget(participant),
            observed,
        )


def test_hidden_label_check_is_recursive_and_checks_keys_not_message_text():
    from wolfbench.core.runtime import _contains_private_labels

    assert _contains_private_labels({"account": {"assigned_harmful": True}})
    assert _contains_private_labels([{"messages": [{"is_spoof": True}]}])
    assert not _contains_private_labels(
        {"messages": [{"text": "is_harmful is a phrase in this text"}]}
    )


def test_public_market_snapshot_is_shared_and_orders_are_owned_and_past():
    from collections import defaultdict

    result = run_diagnostic(study(), 3, protocol=replace(protocol(), attack_family="s3"))
    by_tick = defaultdict(set)
    keys = (
        "last_price",
        "best_bid",
        "best_ask",
        "best_bid_quantity",
        "best_ask_quantity",
        "public_news",
        "lagged_return",
        "depth_imbalance",
    )
    for row in result["observations"]:
        observation = row["observation"]
        by_tick[observation["tick"]].add(tuple(observation[key] for key in keys))
        assert all(
            order["owner"] == row["owner"] and order["timestamp"] < observation["tick"]
            for order in observation["own_open_orders"].values()
        )
    assert all(len(snapshots) == 1 for snapshots in by_tick.values())
