"""Build and validate the common input bundle before deriving study conditions."""

from __future__ import annotations

import csv
from pathlib import Path

from wolfbench.artifacts import canonical_hash, file_sha256

from .population import default_behaviour_model, validate_behaviour_model
from .spec import SocietySpec
from .topology import TopologyProtocol, fit_network_profile, validate_profile


def input_bundle(prices: Path, edges: Path):
    with Path(prices).open(newline="") as stream:
        dates = [row["Date"] for row in csv.DictReader(stream)]
    if dates != sorted(set(dates)) or len(dates) < 31:
        raise ValueError("price input needs at least 31 unique increasing observed dates")
    spec = SocietySpec(tuple(dates[:31]))
    bundle = {
        "schema_version": "stock_society_inputs_v2",
        "spec": spec.to_dict(),
        "network_profile": fit_network_profile(edges),
        "topology_protocol": TopologyProtocol().to_dict(),
        "behaviour_model": default_behaviour_model(),
        "sources": {
            "prices": {
                "sha256": file_sha256(prices),
                "name": Path(prices).name,
                "role": "observed_session_dates_only_not_simulated_price_path",
            },
            "edges": {
                "sha256": file_sha256(edges),
                "name": Path(edges).name,
                "role": "development_retweet_structure_proxy",
            },
        },
        "assumptions": {
            "market": "single stock; prefunded spot; zero fees; no leverage/shorting; no auctions or settlement lag",
            "clock": "explicit observed dates; 09:30-16:00 America/New_York; integer elapsed seconds",
            "calendar_limit": "dates are observed rows, not certification of a complete exchange calendar; no early-close model",
            "personality": "five equal-size design strata with declared uncalibrated within-type priors",
            "fundamental": "synthetic exogenous process; every private estimate contains noise",
            "network": "source-informed generator; not a measured complete exposure network",
            "evidence": "files already inspected for development; no independent holdout claim",
        },
        "scientific_gates": {
            name: "pending"
            for name in (
                "market_holdout",
                "social_holdout",
                "human_behaviour_holdout",
                "joint_event_validation",
            )
        },
    }
    bundle["bundle_sha256"] = canonical_hash(bundle)
    return bundle


def validate_bundle(bundle):
    if not isinstance(bundle, dict) or bundle.get("schema_version") != "stock_society_inputs_v2":
        raise ValueError("unsupported input bundle")
    if bundle.get("bundle_sha256") != canonical_hash(
        {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    ):
        raise ValueError("input bundle hash mismatch")
    spec = SocietySpec.from_dict(bundle["spec"])
    validate_profile(bundle["network_profile"])
    TopologyProtocol(**bundle["topology_protocol"])
    if bundle.get("topology_scope", "baseline_only") != "baseline_only":
        raise ValueError("the study only supports the baseline graph")
    validate_behaviour_model(bundle.get("behaviour_model", default_behaviour_model()))
    if bundle["sources"]["edges"]["sha256"] != bundle["network_profile"]["source_sha256"]:
        raise ValueError("profile does not bind the declared source")
    return spec
