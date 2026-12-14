"""Exercise the public command, including fail-closed behavior."""

import json

import pytest

from wolfbench.artifacts import read_json
from wolfbench.cli import main


def test_frozen_plan_cli_does_not_overwrite_an_existing_plan(capsys, tmp_path):
    path = tmp_path / "plan.json"
    args = ["society", "plan", "--output", str(path)]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    plan = read_json(path)
    assert summary["plan_sha256"] == plan["plan_sha256"]
    assert summary["groups"] == 385 and not summary["formal_experiments_started"]
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2 and read_json(path) == plan
