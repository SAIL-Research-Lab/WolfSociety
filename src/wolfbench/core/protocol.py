"""Stable random streams for paired worlds and their policy branches."""

from wolfbench.artifacts import canonical_hash


def named_seed(seed: int, stream: str, *parts: str | int) -> int:
    """Keep the original namespace so frozen populations and draws stay reproducible."""
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if not 0 <= seed < 2**63:
        raise ValueError("seed is outside the permitted range")
    if type(stream) is not str or not stream:
        raise ValueError("stream must be a nonempty string")
    if any(type(part) not in (str, int) for part in parts):
        raise TypeError("seed coordinates must be strings or integers, never bool")
    return int(canonical_hash(["fixed_population_v2", seed, stream, list(parts)])[:16], 16)
