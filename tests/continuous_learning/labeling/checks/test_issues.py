import dataclasses

import pytest

from continuous_learning.labeling.checks import issues
from continuous_learning.labeling.checks.issues import Issue, Limits


def test_the_defaults_are_the_named_constants():
    limits = Limits()
    assert (limits.min_area, limits.duplicate_iou, limits.edge_margin_px) == (0.0005, 0.9, 0.0)
    assert (limits.island_pixels, limits.island_count) == (16, 5)
    assert limits == Limits(
        issues.MIN_AREA_SHARE,
        issues.DUPLICATE_IOU,
        issues.EDGE_MARGIN_PX,
        issues.ISLAND_PIXELS,
        issues.ISLAND_COUNT,
    )


def test_an_issue_is_immutable_and_has_its_object_kind_and_numbers():
    found = Issue("o3", issues.TINY, {"area": 0.0})
    assert (found.object_id, found.kind, found.values) == ("o3", "tiny", {"area": 0.0})
    assert Issue("o1", issues.CUT).values == {}
    with pytest.raises(dataclasses.FrozenInstanceError):
        found.kind = "cut"  # type: ignore[misc]


def test_the_kinds_are_the_six_checks():
    assert set(issues.KINDS) == {"tiny", "duplicate", "inside", "cut", "self_intersection", "islands"}
