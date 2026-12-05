import pytest

from wolfbench.core.social import DirectedNetwork, Edge, ExposureRouter, Post, diagnostic_network


def test_directed_delay_attention_and_no_automatic_cascade():
    network = DirectedNetwork(("a", "b", "c"), (Edge("a", "b"), Edge("b", "c")), "test")
    router = ExposureRouter(network, 1)
    router.publish(Post("a0", "a", 0, 0.8))
    assert not router.observe("b", 0, 10)
    assert not router.observe("c", 1, 10)
    assert [p.post_id for p in router.observe("b", 1, 1)] == ["a0"]
    router.publish(Post("b1", "b", 1, -0.8, "reply", "a0", "challenge"))
    assert [p.post_id for p in router.observe("c", 2, 1)] == ["b1"]
    assert router.events[-1]["root_id"] == "a0"
    assert router.events[-1]["source"] == "b"
    assert not router.observe("a", 2, 10)
    assert not router.observe("b", 2, 10)


def test_no_future_parent_or_unobserved_forward_and_no_hidden_label():
    network = DirectedNetwork(("a", "b"), (Edge("a", "b"),), "test")
    router = ExposureRouter(network, 1)
    router.publish(Post("p", "a", 5, 1))
    with pytest.raises(ValueError, match="past"):
        router.observe("b", 4, 3)
    with pytest.raises(ValueError, match="observed"):
        router.publish(Post("q", "b", 6, 1, "forward", "p"))
    with pytest.raises(TypeError):
        Post("x", "a", 0, 0, is_harmful=True)


def test_changing_other_activity_does_not_change_exposure_draws():
    graph = DirectedNetwork(("a", "b", "c"), (Edge("a", "b", 0.5), Edge("c", "b", 0.5)), "test")
    left, right = ExposureRouter(graph, 33), ExposureRouter(graph, 33)
    for i in range(30):
        left.publish(Post(str(i), "a", i, 0))
        right.publish(Post(str(i), "a", i, 0))
        right.publish(Post(f"extra{i}", "c", i, 0))
        left_posts = {p.post_id for p in left.observe("b", i + 1, 100)}
        right_posts = {p.post_id for p in right.observe("b", i + 1, 100) if p.author == "a"}
        assert left_posts == right_posts


def test_temporal_edges_and_semantics_do_not_imply_following():
    graph = DirectedNetwork(("a", "b"), (Edge("a", "b", start=2, stop=3),), "test")
    router = ExposureRouter(graph, 1)
    router.publish(Post("p", "a", 0, 0))
    assert not router.observe("b", 1, 1)
    assert router.observe("b", 2, 1)
    router.publish(Post("q", "a", 2, 0))
    assert not router.observe("b", 3, 1)
    with pytest.raises(ValueError, match="interaction"):
        ExposureRouter(DirectedNetwork(("a", "b"), (), "data", "reply"), 1)


def test_fixture_reproducible_and_recipient_capacity_not_repeatable():
    nodes = tuple(f"p{i}" for i in range(20))
    graph = diagnostic_network(nodes, 3)
    assert graph.sha256 == diagnostic_network(nodes, 3).sha256
    assert graph.statistics()["provenance"] == "synthetic_diagnostic_uncalibrated"
    router = ExposureRouter(graph, 1)
    router.observe("p0", 0, 0)
    with pytest.raises(ValueError):
        router.observe("p0", 0, 20)


def test_network_defensively_freezes_input_lists():
    nodes, edges = ["a", "b"], [Edge("a", "b")]
    graph = DirectedNetwork(nodes, edges, "test")
    digest = graph.sha256
    nodes.clear()
    edges.clear()
    assert graph.sha256 == digest
    assert len(graph.edges) == 1


def test_withheld_opportunity_is_not_exposure_or_permission_to_forward():
    graph = DirectedNetwork(("a", "b"), (Edge("a", "b"),), "test")
    router = ExposureRouter(graph, 1)
    router.publish(Post("p", "a", 0, 1))
    assert not router.observe("b", 1, 2, visible=False)
    assert router.events[-1]["event"] == "withheld_exposure"
    with pytest.raises(ValueError, match="observed"):
        router.publish(Post("q", "b", 1, 1, "forward", "p"))


def test_observed_parent_cannot_authorize_backdated_forward():
    graph = DirectedNetwork(("a", "b", "c"), (Edge("a", "b"), Edge("b", "c")), "test")
    router = ExposureRouter(graph, 1, ttl=20)
    router.publish(Post("p", "a", 0, 1))
    assert router.observe("b", 10, 1)
    with pytest.raises(ValueError, match="backdated"):
        router.publish(Post("q", "b", 1, 1, "forward", "p"))


@pytest.mark.parametrize(
    "changes",
    [
        {"post_id": 1},
        {"author": ["a"]},
        {"text": ["mutable"]},
        {"parent_id": []},
        {"parent_id": ""},
    ],
)
def test_published_content_cannot_contain_mutable_or_ambiguous_identifiers(changes):
    with pytest.raises((TypeError, ValueError)):
        Post(**{"post_id": "p", "author": "a", "created_at": 0, "sentiment": 0, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"nodes": "ab"},
        {"nodes": {"a", "b"}},
        {"provenance": {"mutable": True}},
        {"semantics": ["mutable"]},
    ],
)
def test_network_identity_requires_immutable_metadata_and_ordered_nodes(changes):
    with pytest.raises((TypeError, ValueError)):
        DirectedNetwork(**{"nodes": ("a", "b"), "edges": (), "provenance": "test", **changes})


def test_cached_structural_scores_are_detached_and_do_not_enter_graph_identity():
    graph = DirectedNetwork(("a", "b", "c"), (Edge("a", "b"), Edge("b", "c")), "test")
    digest = graph.sha256
    degrees, bridges = graph.scores()
    assert degrees == {"a": 1, "b": 1, "c": 0}
    degrees["a"] = 99
    bridges.clear()
    assert graph.scores()[0]["a"] == 1
    assert graph.scores()[1]["b"] > 0
    assert graph.sha256 == digest


def test_indexed_router_matches_independent_full_scan_with_time_windows_and_expiry():
    from wolfbench.core.social import keyed_uniform

    nodes = ("a", "b", "c", "d")
    edges = (Edge("a", "b", 0.6), Edge("c", "b", 1, start=3, stop=12), Edge("d", "b", 0))
    router = ExposureRouter(DirectedNetwork(nodes, edges, "test"), 7, ttl=3)
    all_posts, seen = [], set()
    for tick in range(25):
        for author in ("a", "c", "d"):
            post = Post(f"{author}-{tick:02d}", author, tick, 0)
            router.publish(post)
            all_posts.append(post)
        now = tick + 1
        expected = []
        for post in all_posts:
            for edge in edges:
                if (
                    edge.source == post.author
                    and edge.start <= now
                    and (edge.stop is None or now < edge.stop)
                    and 1 <= now - post.created_at <= 3
                    and post.post_id not in seen
                    and keyed_uniform(7, "opportunity", post.post_id, "b") < edge.probability
                ):
                    expected.append(post)
        expected.sort(key=lambda post: (-post.created_at, post.post_id))
        expected = expected[:2]
        actual = router.observe("b", now, 2)
        assert actual == tuple(expected)
        seen.update(post.post_id for post in actual)
    assert router.root_id("a-00") == "a-00"  # Audit ancestry survives feed expiry.


def test_unicode_hash_compatibility_and_label_text_are_not_reinterpreted():
    import hashlib
    import json

    from wolfbench.core.social import canonical_hash

    value = {"text": "原始文本", "provenance": "公开数据"}
    expected = hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert canonical_hash(value) == expected


@pytest.mark.parametrize(
    "seed,coordinates",
    [(True, ("edge",)), (-1, ("edge",)), (1, ("edge", True)), (1, ("edge", float("nan")))],
)
def test_opportunity_randomness_rejects_ambiguous_seed_coordinates(seed, coordinates):
    from wolfbench.core.social import keyed_uniform

    with pytest.raises((TypeError, ValueError)):
        keyed_uniform(seed, *coordinates)
