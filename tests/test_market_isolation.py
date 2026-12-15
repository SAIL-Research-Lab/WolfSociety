"""Independent-segment invariance, resource parity and sensitivity to leakage."""

from pathlib import Path

import pytest

from wolfbench.artifacts import read_json
from wolfbench.society import isolation
from wolfbench.society.matrix import research_bundle
from wolfbench.society.runtime import SocietyWorld


def inputs(n=50):
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    return research_bundle(source, dict(stage="development", retail=n, capacity=0.5, seed=101))


def test_partition_retains_identical_customer_and_provider_endowments():
    cell = isolation._cell(inputs())
    pooled, source, outside = cell["markets"]
    assert not cell["outside_differences"]
    for key in ("retail", "background", "initial_cash", "initial_inventory"):
        assert source[key] * 4 == outside[key]
        assert outside[key] + source[key] == pooled[key]
    assert [m["background"] for m in cell["markets"]] == [5, 1, 4]
    a, b = source["samples"]
    assert a["hashes"]["social_events"] != b["hashes"]["social_events"]
    assert a["hashes"]["market_events"] != b["hashes"]["market_events"]
    assert [x["k"] for x in outside["samples"]] == [0, 2]
    assert [x["day"] for x in outside["samples"][0]["probes"]] == [4, 6]
    assert pooled["warmup_sha256"] != outside["warmup_sha256"]


def test_no_rounding_fractional_liquidity_providers():
    with pytest.raises(ValueError, match="proportionally"):
        isolation._cell(inputs(20))


def test_both_outside_trajectories_are_executed_and_compared(monkeypatch):
    branch = SocietyWorld.branch
    observed = []

    def inject(self, k, **kwargs):
        result = branch(self, k, **kwargs)
        if self.context.get("diagnostic_partition") == "outside":
            observed.append(k)
            if k:
                result["plans"][0]["observation"]["unexpected_signal"] = True
        return result

    monkeypatch.setattr(SocietyWorld, "branch", inject)
    assert isolation._cell(inputs())["outside_differences"] == ["plans"]
    assert observed == [0, 2]
