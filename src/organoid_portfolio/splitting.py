"""Deterministic train, validation, and test assignments by donor."""

import math
import random
from collections.abc import Iterable


def group_split(
    donor_ids: Iterable[str],
    seed: int,
    test_fraction: float,
    val_fraction_from_dev: float,
) -> dict[str, str]:
    """Assign each distinct donor to one split using donor-level fractions."""
    if not (0 < test_fraction < 1 and 0 < val_fraction_from_dev < 1):
        raise ValueError("Split fractions must be between zero and one")

    donors = sorted(set(donor_ids))
    if not donors or not donors[0].strip():
        raise ValueError("Split requires nonempty donor IDs")
    test_count = math.ceil(len(donors) * test_fraction)
    development_count = len(donors) - test_count
    val_count = math.ceil(development_count * val_fraction_from_dev)
    if development_count <= val_count:
        raise ValueError("Too few donors for nonempty train, validation, and test splits")

    random.Random(seed).shuffle(donors)
    validation_end = test_count + val_count
    return {
        **dict.fromkeys(donors[:test_count], "test"),
        **dict.fromkeys(donors[test_count:validation_end], "validation"),
        **dict.fromkeys(donors[validation_end:], "train"),
    }
