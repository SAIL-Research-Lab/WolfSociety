import pytest

from wolfbench.core.protocol import named_seed


def test_seed_streams_match_the_frozen_namespace():
    assert named_seed(73, "profile", "p000001") == 13576723865809979591
    assert named_seed(73, "intent", "p000001") == 1252634521453208070
    assert named_seed(73, "wake", "p000001", 1, 0) == 18428724437652769275


@pytest.mark.parametrize(
    "args", [(True, "market"), (1, ""), (1, "market", False), (-1, "market"), (2**63, "market")]
)
def test_seed_rejects_ambiguous_or_out_of_range_coordinates(args):
    with pytest.raises((TypeError, ValueError)):
        named_seed(*args)
