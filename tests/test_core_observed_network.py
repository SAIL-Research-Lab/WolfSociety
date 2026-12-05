import pytest

from wolfbench.core.observed_network import load_retweet_edges


def test_observed_ids_and_counts_preserved_with_explicit_hypothesis(tmp_path):
    path = tmp_path / "graph.csv"
    path.write_text("source,target,weight\n1234567890123456789,1234567890123456788,12\n")
    observed = load_retweet_edges(path)
    assert len(observed.nodes) == 2
    assert observed.edges[0][2] == 12
    with pytest.raises(ValueError, match="explicit"):
        observed.exposure_hypothesis(probability=0.3, assumption="")
    graph, evidence = observed.exposure_hypothesis(probability=0.3, assumption="sensitivity only")
    assert graph.edges[0].probability == 0.3  # Count 12 is not a probability.
    assert not evidence["calibrated"]
    assert evidence["date"] is None
    assert set(evidence["node_id_mapping"]) == set(observed.nodes)


@pytest.mark.parametrize("row", ["a,b,NaN", "a,b,0", "a,b,1.5", "a,a,1", "a,b,1\na,b,1"])
def test_unknown_transformations_rejected(tmp_path, row):
    path = tmp_path / "graph.csv"
    path.write_text(row)
    with pytest.raises(ValueError):
        load_retweet_edges(path)


def test_graph_and_source_digest_are_derived_from_the_same_captured_bytes(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    path = tmp_path / "graph.csv"
    path.write_text("a,b,1\n")
    captured = b"source,target,weight\nc,d,3\n"
    calls = []

    def capture(self):
        calls.append(self)
        return captured

    monkeypatch.setattr(Path, "read_bytes", capture)
    observed = load_retweet_edges(path)
    assert observed.edges == (("c", "d", 3),)
    assert observed.source_sha256 == hashlib.sha256(captured).hexdigest()
    assert calls == [path]


@pytest.mark.parametrize(
    "changes", [{"source_sha256": ["a"] * 64}, {"sampling": {"mutable": 1}}, {"date": []}]
)
def test_observed_provenance_is_immutable_metadata(changes):
    from wolfbench.core.observed_network import ObservedRetweetNetwork

    with pytest.raises((TypeError, ValueError)):
        ObservedRetweetNetwork(**{"source_sha256": "a" * 64, "edges": (("a", "b", 1),), **changes})
