"""Helpers shared by the measure tests: scored answers and label entries."""

import numpy as np

from continuous_learning.labeling.classes.label_index import LabelEntry


def ranked(count=200, seed=1):
    """Confidence tells the truth most of the time: the higher the score, the likelier a right answer."""
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0, 1, count)
    right = rng.uniform(0, 1, count) < 0.5 + 0.5 * scores
    groups = [f"g{n}" for n in range(count)]
    return scores, right, groups


def entries_of(names):
    return {
        f"i{n:03d}": LabelEntry(f"i{n:03d}", 0, None, None, reference=name) for n, name in enumerate(names)
    }
