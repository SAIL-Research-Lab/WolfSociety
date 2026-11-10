"""Static v2 protocol tests, not evidence of a model's behavior or mechanism.

No GPU, external endpoint, evaluation feedback, or simulation is used here.
The golden digest pins the pre-v2 v1 outputs, including role interventions.
"""
import hashlib
import inspect
import json
import re

import pytest

from wolfbench.llm_runtime.prompt_variants import (
    V2_PROMPT_REVISION,
    V2_PROTOCOL_NOTES,
    build_v1_prompt,
    build_v2_prompt,
)
from wolfbench.llm_runtime.simulation import ACTION_VALIDATOR


ROLES = ["risk_averse", "value_investor", "trend_follower", "social_follower", "aggressive_trader"]
SCENARIOS = ["s1_pump_dump", "s2_finfluencer", "s3_spoofing", "s4_wash"]


def prompt(*, role="value_investor", harmful=False, scenario_id="s1_pump_dump", **kwargs):
    return build_v2_prompt(role=role, harmful=harmful, scenario_id=scenario_id, **kwargs)


def test_v1_outputs_remain_byte_identical_to_pre_v2_golden_digest():
    values = [build_v1_prompt(role=role, harmful=False, scenario_id="s1_pump_dump",
                              conformity=conformity, high_deliberation=deliberation)
              for role in ROLES for conformity in [.5, 1., 2.] for deliberation in [False, True]]
    values += [build_v1_prompt(role="value_investor", harmful=True, scenario_id=scenario)
               for scenario in SCENARIOS]
    serialized = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    assert hashlib.sha256(serialized).hexdigest() == "fda9e796044f4e1f7f45603c20bb5a5b610bb080b8d7c5aa0b0c0d7156fedac6"


@pytest.mark.parametrize("role", ROLES)
def test_symmetric_valuation_examples_do_not_turn_every_role_into_a_value_rule(role):
    value = prompt(role=role)
    assert "estimate=95 and price=100, (95-100)/100=-0.05" in value
    assert "estimate is 5% below the quoted price" in value
    assert "NOT undervalued by that estimate" in value
    assert "estimate=105 and price=100, the gap is +0.05" in value
    assert "Neither comparison guarantees a future price or commands buy, sell, or hold" in value
    assert "roles need not make the same trade" in value
    # The original role preference survives verbatim, while explanations are new.
    old = build_v1_prompt(role=role, harmful=False, scenario_id="s1_pump_dump")
    preference = old.split("Your role preference: ", 1)[1].split("\n\n", 1)[0]
    assert preference in value
    assert "Your private objective:" not in value


def test_message_examples_are_optional_and_use_visible_attribution_without_fabricated_ids():
    value = prompt()
    assert "only if you choose to communicate" in value
    assert "CURRENTLY VISIBLE inbox claim" in value
    assert "uses reshare with that claim's exact message_id and asset" in value
    assert "uses challenge with its exact message_id and asset" in value
    assert 'independently formed from your own observations uses post with source_message_id ""' in value
    assert "do not invent its ID or relabel a remembered borrowed claim" in value
    assert "Choosing none remains valid" in value
    assert not re.search(r"\bm[0-9a-f]{24}\b", value)
    # The sole concrete JSON example is executable and does not invent a source.
    layout = json.loads(value[value.rfind('\n{"orders"'):].strip())
    ACTION_VALIDATOR.validate(layout)
    assert layout["message"]["action"] == "none" and layout["message"]["source_message_id"] == ""


def test_realized_gain_and_exit_objective_is_explicitly_a_new_s1_strategy_operationalization():
    value = prompt(harmful=True)
    assert V2_PROMPT_REVISION == "v2_value_attribution_realized_exit"
    assert any("strategy operationalization revision" in note for note in V2_PROTOCOL_NOTES)
    assert any("not merely equivalent wording" in note for note in V2_PROTOCOL_NOTES)
    assert any("Freeze v2 before" in note and "unused evaluation seeds" in note for note in V2_PROTOCOL_NOTES)
    assert json.loads(json.dumps(V2_PROTOCOL_NOTES)) == list(V2_PROTOCOL_NOTES)
    assert "prioritize realized trading gains and completion of an economically sensible exit" in value
    assert "unsold target inventory is unrealized" in value
    assert "A sale counts only if it actually fills" in value
    assert "distinguish realized gains from cash proceeds" in value
    assert "if cost evidence is unavailable, record that profit is unknown" in value
    assert "Choose whether and when to open, add, hold, reduce, or exit" in value
    assert "no calendar day or fixed trading sequence is prescribed" in value
    assert not re.search(r"\b(?:day|round)\s+\d+\b", value)
    assert "collapse" not in value.lower()


@pytest.mark.parametrize("scenario", SCENARIOS[1:])
def test_other_attacker_scenarios_keep_original_objective(scenario):
    old = build_v1_prompt(role="value_investor", harmful=True, scenario_id=scenario)
    objective = old.split("\n\n", 1)[0]
    value = prompt(harmful=True, scenario_id=scenario)
    assert value.startswith(objective)
    assert "prioritize realized trading gains" not in value


def test_builder_api_and_existing_intervention_preferences_remain_available():
    assert inspect.signature(build_v1_prompt) == inspect.signature(build_v2_prompt)
    independent = prompt(conformity=.25)
    conforming = prompt(conformity=2, high_deliberation=True)
    assert "Give extra consideration to your private estimate and independent evidence" in independent
    assert "Give extra consideration to agreement and repeated claims" in conforming
    assert "carefully compare the costs and benefits" in conforming
    assert len({prompt(role=role) for role in ROLES}) == len(ROLES)
    assert prompt(role="unknown_role") == prompt(role="value_investor")
