"""Tests of segmentation.card."""

from types import SimpleNamespace

from continuous_learning.ml.segmentation.card import level_rule, segment_result


def test_the_result_of_a_training_names_the_version_its_output_and_its_levels():
    run = SimpleNamespace(
        number=4,
        annotation_type="segmentation",
        choice=SimpleNamespace(family=SimpleNamespace(id="fake-semantic"), variant={"id": "tiny"}),
        reading=SimpleNamespace(output="region_probs"),
        measured=SimpleNamespace(summary={"status": "ok"}),
        levels={"likely": 2, "uncertain": 1},
    )
    card = {"counts": {"classes": 2}, "timing": {"seconds": 3.5}, "checked": {"images": 3, "found": 1}}
    done = segment_result(run, card)  # type: ignore[arg-type]
    assert done["cancelled"] is False and done["model"] == 4 and done["output"] == "region_probs"
    assert (done["family"], done["variant"], done["seconds"]) == ("fake-semantic", "tiny", 3.5)
    assert done["levels"] == {"likely": 2, "uncertain": 1} and done["measure"] == {"status": "ok"}
    assert done["checked"] == {"images": 3, "found": 1}


def test_the_rule_of_a_segmentation_card_names_masks_or_regions_never_boxes():
    for output, unit in (("instance_masks", "masks"), ("region_probs", "regions")):
        rule = level_rule(output)
        assert unit in rule and "box score" not in rule and "boxes" not in rule
        assert rule.endswith("box_levels.score_calibration)")
