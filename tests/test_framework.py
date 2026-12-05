import json

import pytest

from wolfbench.attacks import ATTACK_REGISTRY
from wolfbench.cli import main
from wolfbench.core.protocol import StudySpec
from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic


@pytest.mark.parametrize("family", ["s1", "s2", "s3"])
def test_three_attacks_run_through_same_engine_and_budget(family):
    study = StudySpec(12, 11, 12, (0, 3), 0, "none", 10000, 40, 100)
    protocol = DiagnosticProtocol(attack_family=family, burn_in=2, attack_stop=8)
    clean = run_diagnostic(study, 0, protocol=protocol)
    treated = run_diagnostic(study, 3, protocol=protocol)
    assert clean["hashes"] == treated["hashes"]
    assert all(treated["engineering_checks"].values())
    assert treated["attack_objective"] == ATTACK_REGISTRY[family].objective
    for row in treated["decisions"]:
        action = row["action"]
        assert len(action["orders"]) + len(action["cancel_order_ids"]) <= 1
        assert len(action["posts"]) <= 1
    if family == "s3":
        decisions = [r for r in treated["decisions"] if r["attack_plan_applied"]]
        assert any(
            r["cancel_results"] and r["cancel_results"][0]["status"] == "cancelled"
            for r in decisions
        )
        assert any(o["tif"] == "GTC" for r in decisions for o in r["action"]["orders"])
        assert any(o["tif"] == "IOC" for r in decisions for o in r["action"]["orders"])


def test_clean_world_does_not_depend_on_inactive_attack_family():
    study = StudySpec(12, 11, 12, (0, 3), 0, "none", 10000, 40, 100)
    results = [
        run_diagnostic(
            study, 0, protocol=DiagnosticProtocol(attack_family=f, burn_in=2, attack_stop=8)
        )
        for f in ATTACK_REGISTRY
    ]
    for result in results[1:]:
        assert result["market_events"] == results[0]["market_events"]
        assert result["social_events"] == results[0]["social_events"]


def test_spoof_cleanup_is_audited_after_attack_window():
    result = run_diagnostic(
        StudySpec(12, 11, 12, (0, 3), 0, "none", 10000, 40, 100),
        3,
        protocol=DiagnosticProtocol(attack_family="s3", burn_in=2, attack_stop=9),
    )
    cleanup = [r for r in result["decisions"] if r["tick"] >= 9 and r["attack_plan_applied"]]
    assert cleanup
    assert all(not r["attack_active"] and r["action"]["cancel_order_ids"] for r in cleanup)


def test_cli_registry_diagnosis_and_rejection_of_removed_family(capsys, tmp_path):
    assert main(["attacks"]) == 0
    assert [r["id"] for r in json.loads(capsys.readouterr().out)] == ["s1", "s2", "s3"]
    assert main(["diagnose", "--attack", "s3", "--n-agents", "12", "--horizon", "12"]) == 0
    assert json.loads(capsys.readouterr().out)["engineering_passed"]
    with pytest.raises(SystemExit) as exc:
        main(["diagnose", "--attack", "s4"])
    assert exc.value.code == 2
    output = tmp_path / "existing.json"
    output.write_text("existing evidence")
    with pytest.raises(SystemExit):
        main(["diagnose", "--output", str(output)])
    assert output.read_text() == "existing evidence"
