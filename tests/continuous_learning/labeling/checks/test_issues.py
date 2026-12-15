import dataclasses

import pytest

from continuous_learning.labeling.checks import issues
from continuous_learning.labeling.checks.issues import Issue, Limits


def test_the_defaults_are_the_named_constants():
    limits = Limits()
    assert (limits.min_area, limits.duplicate_iou) == (0.0005, 0.9)
    assert (limits.island_pixels, limits.island_count) == (16, 5)
    assert limits == Limits(
        issues.MIN_AREA_SHARE,
        issues.DUPLICATE_IOU,
        issues.ISLAND_PIXELS,
        issues.ISLAND_COUNT,
    )


def test_an_issue_is_immutable_and_has_its_object_kind_and_numbers():
    found = Issue("o3", issues.TINY, {"area": 0.0})
    assert (found.object_id, found.kind, found.values) == ("o3", "tiny", {"area": 0.0})
    assert Issue("o1", issues.INSIDE).values == {}
    with pytest.raises(dataclasses.FrozenInstanceError):
        found.kind = "inside"  # type: ignore[misc]


def test_the_kinds_are_the_five_checks_and_the_edge_of_the_image_is_none():
    assert set(issues.KINDS) == {"tiny", "duplicate", "inside", "self_intersection", "islands"}
