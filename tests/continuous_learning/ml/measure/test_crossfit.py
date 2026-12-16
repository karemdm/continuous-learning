"""Tests of crossfit."""

import numpy as np

from continuous_learning.ml.measure.crossfit import FOLDS, both_sides, image_folds, split


def test_a_group_stays_whole_in_one_part():
    groups = [f"g{n // 2}" for n in range(40)]
    flags = [n % 4 < 2 for n in range(40)]
    part = split(groups, flags)
    for name in set(groups):
        assert len({int(part[n]) for n, group in enumerate(groups) if group == name}) == 1
    assert both_sides(part, np.asarray(flags), FOLDS)


def test_the_same_images_always_give_the_same_parts():
    groups = [f"g{n}" for n in range(30)]
    flags = [n < 10 for n in range(30)]
    assert (split(groups, flags) == split(groups, flags)).all()


def test_too_few_groups_split_the_images_one_by_one():
    groups = ["a"] * 10 + ["b"] * 10
    flags = [True] * 10 + [False] * 10
    part = split(groups, flags)
    assert (part == image_folds(np.asarray(flags), FOLDS, 0)).all() or both_sides(
        part, np.asarray(flags), FOLDS
    )
    assert len({int(part[n]) for n in range(10)}) == FOLDS


def test_one_by_one_each_side_is_spread_evenly():
    flags = np.array([True] * 7 + [False] * 13)
    part = image_folds(flags, FOLDS, 3)
    counts = np.bincount(part[flags], minlength=FOLDS)
    assert counts.max() - counts.min() <= 1
    assert both_sides(part, flags, FOLDS)
