from continuous_learning.web.api.models.model_group_schemas import GroupRowOut, GroupsOut


def test_a_group_keeps_the_metric_of_the_version_and_drops_no_absent_key():
    row = GroupRowOut.model_validate(
        {"group": "a", "n": 3, "images": 3, "status": "measured", "macro_f1": {"value": 0.5}}
    )
    assert row.model_dump(exclude_unset=True) == {
        "group": "a",
        "n": 3,
        "images": 3,
        "status": "measured",
        "macro_f1": {"value": 0.5},
    }


def test_the_cut_offs_of_the_sizes_are_kept_only_when_given():
    base = {
        "model": 1,
        "by": "tag",
        "metric": "map50",
        "unit": "objects",
        "measured": 4,
        "similar_to_example": 0,
        "floor": 10,
        "resamples": 1000,
        "seed": 0,
        "groups": [],
    }
    assert GroupsOut.model_validate(base).model_dump(exclude_unset=True).get("sizes") is None
