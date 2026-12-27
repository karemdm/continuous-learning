from dataclasses import replace

import numpy as np
import pytest
from tests.conftest import answer_of
from tests.continuous_learning.ml.segmentation.test_segment import SEGMENTATION, WAIT, SegmentKit

from continuous_learning.core.workspace import Workspace
from continuous_learning.data.groups import save_groups
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.segmentation.measure import (
    Reading,
    measure_reference,
    read_map,
    read_matches,
    read_views,
    reference_images,
    write_matches,
    write_views,
)
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.projects.evaluate_options import write_leave_out_difficult


@pytest.fixture
def kit(tmp_path, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        made = SegmentKit(workspace, tmp_path / "src", make_image)
        yield made
        made.scheduler.shutdown()


def test_a_training_of_objects_measures_the_reference_and_keeps_the_worst_images(kit):
    kit.populate(teach=12, unlabelled=1)
    held = kit.add_reference(12)
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    measure = list_cards(kit.project_dir)[0]["measure"]
    assert (measure["output"], measure["status"], measure["without_answer"]) == (
        "instance_masks",
        "measured",
        0,
    )
    assert measure["n"] == {"images": 12, "instances": 24} and measure["map50"]["value"] is not None
    assert done.result["measure"] == measure
    views = read_views(kit.project_dir, 1)
    assert views is not None and {item["image_id"] for item in views} == set(held)
    assert {"iou", "matches", "unmatched_predictions", "unmatched_references"} <= set(views[0])
    assert read_map(kit.project_dir, 1, held[0]) is None  # objects keep no class map
    kept = read_matches(kit.project_dir, 1)
    assert kept is not None and set(kept.references) == set(held)
    assert kept.references[held[0]] == {kit.class_ids[0]: 1, kit.class_ids[1]: 1}
    assert sum(len(rows) for rows in kept.predictions.values()) > 0
    scores = [row[1] for row in kept.predictions[kit.class_ids[0]]]
    assert scores == sorted(scores, reverse=True)
    write_matches(kit.project_dir, 1, None)
    assert read_matches(kit.project_dir, 1) is None


def test_a_reference_image_nearly_the_same_as_an_example_is_left_out_of_the_measure(kit):
    taught = kit.populate(teach=12, unlabelled=0)["taught"]
    held = kit.add_reference(12)
    save_groups(kit.project_dir, "fp", 0.95, {taught[0]: "g", held[0]: "g", held[1]: "g"})
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    measure = list_cards(kit.project_dir)[0]["measure"]
    assert measure["n"] == {"images": 10, "instances": 20} and measure["similar_to_example"] == 2
    views = read_views(kit.project_dir, 1)
    assert views is not None and {item["image_id"] for item in views} == set(held[2:])


def test_a_training_of_regions_measures_miou_and_keeps_the_predicted_maps(kit):
    kit.populate(teach=12, unlabelled=1)
    held = kit.add_reference(12)
    done = kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    measure = list_cards(kit.project_dir)[0]["measure"]
    assert (measure["output"], measure["status"]) == ("region_probs", "measured")
    assert measure["n"]["images"] == 12 and measure["miou"]["value"] is not None
    views = read_views(kit.project_dir, 1)
    assert views is not None and len(views) == 12 and views[0]["classes"]
    predicted = read_map(kit.project_dir, 1, held[0])
    assert predicted is not None and predicted.shape == (60, 80) and predicted.min() >= -1
    assert read_matches(kit.project_dir, 1) is None  # regions keep maps, not matches


def test_without_a_reference_the_measure_says_so_and_a_missing_answer_is_counted(kit, tmp_path):
    kit.populate(teach=6, unlabelled=1)
    kit.scheduler.wait(kit.train().id, WAIT)
    assert list_cards(kit.project_dir)[0]["measure"]["status"] == "none"
    held = kit.add_reference(2)
    entries = {image_id: entry for image_id, entry in open_entries(kit.labels, kit.pid, SEGMENTATION).items()}
    assert reference_images(entries) == held and reference_images({"x": None}) == []
    reading = Reading(
        kit.labels,
        kit.project_dir,
        kit.pid,
        SEGMENTATION,
        kit.images.load(kit.pid),
        tmp_path / "nothing",
        kit.class_ids,
        {},
        0.5,
    )
    found = measure_reference(reading, "instance_masks", entries, {}, 0.25, [])
    assert (found.summary["status"], found.summary["without_answer"], found.images) == ("none", 2, [])


def test_the_views_of_a_measure_are_replaced_by_the_next_one(kit):
    kit.populate(teach=2, unlabelled=0)
    assert read_views(kit.project_dir, 1) is None
    kit.scheduler.wait(kit.train().id, WAIT)
    write_views(
        kit.project_dir, 1, [{"image_id": "a", "iou": 0.5}], {"a": np.zeros((4, 5), dtype=np.int64) - 1}
    )
    assert read_views(kit.project_dir, 1) == [{"image_id": "a", "iou": 0.5}]
    assert read_map(kit.project_dir, 1, "a").shape == (4, 5)
    write_views(kit.project_dir, 1, [], {})
    assert read_views(kit.project_dir, 1) == [] and read_map(kit.project_dir, 1, "a") is None


def flagged_reference(kit, count: int) -> list[str]:
    """Add reference images whose polygon (the triangle) is flagged Difficult."""
    ids = kit.add_images(count)
    for image_id in ids:
        shapes = [
            replace(item, flags=frozenset({"difficult"})) if item.kind == "polygon" else item
            for item in kit.shapes()
        ]
        answer_of(
            kit.labels.import_shape_reference_batch(
                kit.pid,
                [ObjectImport(image_id, tuple(shapes), True)],
                "measure_all",
                annotation_type=SEGMENTATION,
            )
        )
    return ids


@pytest.mark.parametrize("chosen", [False, True])
def test_the_measure_of_objects_reads_the_saved_choice_about_difficult_polygons(kit, chosen):
    kit.populate(teach=12, unlabelled=0)
    held = flagged_reference(kit, 12)
    write_leave_out_difficult(kit.project_dir, SEGMENTATION, chosen)
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    measure = list_cards(kit.project_dir)[0]["measure"]
    assert measure["leave_out_difficult"] is chosen
    assert measure["n"] == {"images": 12, "instances": 12 if chosen else 24}
    assert measure["left_out"] == (12 if chosen else 0)
    kept = read_matches(kit.project_dir, 1)
    assert kept is not None and kept.left_out == ({image_id: 1 for image_id in held} if chosen else {})
    assert all(kit.class_ids[1] not in counts for counts in kept.references.values()) is chosen
    views = read_views(kit.project_dir, 1)
    assert views is not None and all(
        {item["class"] for item in view["unmatched_references"]}
        <= ({kit.class_ids[0]} if chosen else set(kit.class_ids))
        for view in views
    )


@pytest.mark.parametrize("chosen", [False, True])
def test_the_measure_of_regions_does_not_count_the_pixels_of_difficult_polygons(kit, chosen):
    kit.populate(teach=12, unlabelled=0)
    flagged_reference(kit, 12)
    write_leave_out_difficult(kit.project_dir, SEGMENTATION, chosen)
    done = kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    measure = list_cards(kit.project_dir)[0]["measure"]
    assert (measure["leave_out_difficult"], measure["left_out"]) == (chosen, 12 if chosen else 0)
    classes = {row["class"]: row for row in measure["classes"]}
    assert (classes[kit.class_ids[1]]["pixels"] == 0) is chosen and (
        classes[kit.class_ids[1]]["images"] == 0
    ) is chosen
    assert classes[kit.class_ids[0]]["pixels"] > 0
