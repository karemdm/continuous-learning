import numpy as np

from continuous_learning.ml.detection.box_matching import Detection, ImageBoxes, Reference, match_dataset
from continuous_learning.ml.measure import by_group as bg
from continuous_learning.ml.measure.by_group_read import box_sizes
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, MEASURED, NO_REFERENCE, NOT_ENOUGH_DATA

RESAMPLES = 200


def answered(count, wrong_every=0, prefix="i"):
    """``count`` images of each of two classes; every ``wrong_every``-th answer is the other class."""
    found = []
    for name, other in (("a", "b"), ("b", "a")):
        for n in range(count):
            bad = wrong_every and n % wrong_every == 0
            found.append(bg.Answered(f"{prefix}{name}{n:02d}", name, other if bad else name))
    return found


def test_the_size_of_an_object_follows_the_written_cut_offs():
    assert bg.size_of(bg.SMALL_BELOW / 2) == 0
    assert bg.size_of(bg.SMALL_BELOW) == 1 and bg.size_of(bg.LARGE_FROM / 2) == 1
    assert bg.size_of(bg.LARGE_FROM) == 2 and bg.size_of(0.9) == 2
    assert bg.size_of(None) == bg.UNKNOWN
    assert bg.SIZES == ("small", "medium", "large") and 0 < bg.SMALL_BELOW < bg.LARGE_FROM < 1


def test_much_worse_needs_two_numbers_whose_intervals_do_not_overlap():
    low = bg.Measured(20, 20, MEASURED, {"value": 0.4, "low": 0.3, "high": 0.5})
    high = bg.Measured(20, 20, MEASURED, {"value": 0.9, "low": 0.8, "high": 1.0})
    near = bg.Measured(20, 20, MEASURED, {"value": 0.6, "low": 0.45, "high": 0.7})
    assert bg.much_worse(low, high) and not bg.much_worse(high, low)
    assert not bg.much_worse(low, near)  # the intervals overlap
    assert not bg.much_worse(bg.Measured(3, 3, NOT_ENOUGH_DATA), high)
    assert not bg.much_worse(low, bg.Measured(0, 0, NO_REFERENCE))


def test_a_classification_group_gives_the_macro_f1_of_the_whole_measure_and_its_floor():
    images = answered(FLOOR_PER_CLASS)
    found = bg.class_measured(images, range(len(images)), RESAMPLES)
    assert found.status == MEASURED and found.n == found.images == 2 * FLOOR_PER_CLASS
    assert found.value is not None and found.value["value"] == 1.0 and found.value["bound"] == "wilson"
    few = bg.class_measured(images, [0, 1, 2, FLOOR_PER_CLASS], RESAMPLES)
    assert few.status == NOT_ENOUGH_DATA and few.value is None and few.n == 4
    assert bg.class_measured(images, [], RESAMPLES).status == NO_REFERENCE


def test_images_are_split_by_their_keys_with_a_group_for_the_images_without_one():
    keys = [["Night", "rain"], ["Night"], [], ["day"], []]
    parts = bg.image_parts(keys, untagged=True)
    assert [key for key, _, _ in parts] == ["day", "Night", "rain", None]  # by name without regard to case
    by_key = {key: (inside, rest) for key, inside, rest in parts}
    assert by_key["Night"] == ([0, 1], [2, 3, 4]) and by_key["rain"] == ([0], [1, 2, 3, 4])
    assert by_key[None] == ([2, 4], [0, 1, 3])
    assert [key for key, _, _ in bg.image_parts(keys, untagged=False)] == ["day", "Night", "rain"]
    assert bg.image_parts([["x"], ["x"]], untagged=True) == [("x", [0, 1], [])]  # no image without a key


def test_groups_that_match_the_classes_one_to_one_repeat_the_measure_per_class():
    assert bg.same_as_classes([["daisy"], ["daisy"], ["rose"]], ["a", "a", "b"])  # a folder per class
    assert bg.same_as_classes([["night"], [], []], ["a", "b", "b"])  # the images without a tag are a group
    assert not bg.same_as_classes([["x"], ["y"], ["y"]], ["a", "a", "b"])  # a group of two classes
    assert not bg.same_as_classes([["x"], ["y"]], ["a", "a"])  # a class in two groups
    assert not bg.same_as_classes([["x"], ["x"]], ["a", "a"])  # one group: nothing is split


def test_a_classification_group_much_worse_than_the_rest_is_flagged():
    good, bad = answered(15, prefix="d"), answered(15, wrong_every=2, prefix="n")
    images = good + bad
    keys = [["day"]] * len(good) + [["night"]] * len(bad)
    rows = bg.group_rows(
        bg.image_parts(keys, untagged=True),
        lambda chosen: bg.class_measured(images, chosen, RESAMPLES),
        "macro_f1",
    )
    assert [row["group"] for row in rows] == ["day", "night"]
    day, night = rows
    assert day["status"] == night["status"] == MEASURED and day["n"] == night["n"] == 30
    assert night["much_worse"] and not day["much_worse"]
    assert night["macro_f1"]["high"] < day["macro_f1"]["low"]


def test_a_group_below_the_floor_has_no_number_and_is_never_much_worse():
    images = answered(15, wrong_every=2)
    keys = [["few"] if n < 3 else [] for n in range(len(images))]
    rows = bg.group_rows(
        bg.image_parts(keys, untagged=True), lambda c: bg.class_measured(images, c, RESAMPLES), "macro_f1"
    )
    few = rows[0]
    assert few["group"] == "few" and few["status"] == NOT_ENOUGH_DATA and few["n"] == 3
    assert "macro_f1" not in few and few["much_worse"] is False
    assert rows[1]["group"] is None and rows[1]["n"] == 27


def boxes(count, small_found=True, large_found=True):
    """``count`` images with one small and one large cat each, found or missed."""
    small, large = [0.0, 0.0, 0.04, 0.04], [0.3, 0.3, 0.5, 0.5]
    images = []
    for n in range(count):
        predictions = []
        if small_found:
            predictions.append(Detection("cat", small, 0.9))
        if large_found:
            predictions.append(Detection("cat", large, 0.8))
        references = [Reference("cat", small), Reference("cat", large)]
        images.append(ImageBoxes(f"i{n:02d}", references, predictions, None, True))
    return images


def sized(images):
    return box_sizes(images, match_dataset(images, (0.5,)))


def test_objects_are_split_by_size_and_a_size_the_model_misses_is_much_worse():
    images = boxes(FLOOR_PER_CLASS + 5, small_found=False)
    classes = sized(images)
    assert classes[0].reference_sizes[:, 0].sum() == FLOOR_PER_CLASS + 5  # the small boxes
    assert classes[0].reference_sizes[:, 2].sum() == FLOOR_PER_CLASS + 5  # the large boxes
    parts = bg.object_parts(None, len(images), untagged=False)
    assert [key for key, _, _ in parts] == list(bg.SIZES)
    rows = bg.group_rows(parts, lambda part: bg.objects_measured(classes, images, part, RESAMPLES), "map50")
    small, medium, large = rows
    assert small["status"] == MEASURED and small["map50"]["value"] == 0.0 and small["much_worse"]
    assert large["status"] == MEASURED and large["map50"]["value"] == 1.0 and not large["much_worse"]
    assert medium["status"] == NO_REFERENCE and medium["n"] == 0 and "map50" not in medium
    assert small["n"] == FLOOR_PER_CLASS + 5 and small["images"] == len(images)


def test_a_false_positive_counts_in_the_size_of_its_own_box_and_a_match_in_the_size_of_its_reference():
    reference = Reference("cat", [0.3, 0.3, 0.5, 0.5])
    images = [
        ImageBoxes("i0", [reference], [Detection("cat", [0.3, 0.3, 0.5, 0.5], 0.9)], None, True),
        ImageBoxes("i1", [], [Detection("cat", [0.0, 0.0, 0.01, 0.01], 0.7)], None, True),
    ]
    (cat,) = sized(images)
    assert cat.prediction_size.tolist() == [2, 0]
    small = bg.selected(cat, bg.ObjectPart(np.ones(2, dtype=bool), (0,)))
    large = bg.selected(cat, bg.ObjectPart(np.ones(2, dtype=bool), (2,)))
    assert len(small.score) == 1 and small.references.sum() == 0
    assert len(large.score) == 1 and large.references.tolist() == [1, 0]
    only_i1 = bg.selected(cat, bg.ObjectPart(np.array([False, True])))
    assert only_i1.image.tolist() == [0] and only_i1.references.tolist() == [0]


def test_objects_grouped_by_image_keep_every_size_and_follow_the_floor():
    images = boxes(FLOOR_PER_CLASS) + boxes(3, large_found=False)
    images = [ImageBoxes(f"x{n:02d}", i.references, i.predictions) for n, i in enumerate(images)]
    classes = sized(images)
    keys = [["clear"]] * FLOOR_PER_CLASS + [["fog"]] * 3
    rows = bg.group_rows(
        bg.object_parts(keys, len(images), untagged=True),
        lambda part: bg.objects_measured(classes, images, part, RESAMPLES),
        "map50",
    )
    clear, fog = rows
    assert (
        clear["status"] == MEASURED and clear["n"] == 2 * FLOOR_PER_CLASS and clear["map50"]["value"] == 1.0
    )
    assert fog["status"] == NOT_ENOUGH_DATA and fog["n"] == 6 and fog["images"] == 3 and "map50" not in fog


def test_the_map50_of_a_group_is_seeded_and_counts_near_duplicates_together():
    images = boxes(FLOOR_PER_CLASS + 2, small_found=False)
    classes = sized(images)
    part = bg.ObjectPart(np.ones(len(images), dtype=bool))
    first = bg.objects_measured(classes, images, part, RESAMPLES, seed=3)
    assert first == bg.objects_measured(classes, images, part, RESAMPLES, seed=3)
    assert first.value is not None and first.value["value"] == 0.505  # the 101-point AP of half the boxes
    grouped = [bg.MeasuredImage(image.image_id, f"g{n % 3}") for n, image in enumerate(images)]
    together = bg.objects_measured(classes, grouped, part, RESAMPLES)
    assert together.value is not None and together.value["bound"] == "wilson"  # the draws never vary
    assert together.value["high"] - together.value["low"] > first.value["high"] - first.value["low"]


def test_a_much_worse_group_gives_the_rest_and_its_wrong_images():
    good, bad = answered(15, prefix="d"), answered(15, wrong_every=2, prefix="n")
    images = good + bad
    keys = [["day"]] * len(good) + [["night"]] * len(bad)
    rows = bg.group_rows(
        bg.image_parts(keys, untagged=True),
        lambda chosen: bg.class_measured(images, chosen, RESAMPLES),
        "macro_f1",
        lambda chosen: bg.class_wrong(images, chosen),
    )
    day, night = rows
    assert "rest" not in day and "errors" not in day and "error_ids" not in day
    assert night["rest"]["value"] == 1.0 and night["errors"] == 16 == len(night["error_ids"])
    assert night["error_ids"] == sorted(night["error_ids"]) and all(
        i.startswith("n") for i in night["error_ids"]
    )


def test_the_wrong_images_of_a_much_worse_group_are_capped_for_the_data_filter(monkeypatch):
    monkeypatch.setattr(bg, "ERRORS_SHOWN", 3)
    images = answered(15, prefix="d") + answered(15, wrong_every=2, prefix="n")
    keys = [["day"]] * 30 + [["night"]] * 30
    rows = bg.group_rows(
        bg.image_parts(keys, untagged=False),
        lambda chosen: bg.class_measured(images, chosen, RESAMPLES),
        "macro_f1",
        lambda chosen: bg.class_wrong(images, chosen),
    )
    assert rows[1]["errors"] == 16 and len(rows[1]["error_ids"]) == 3


def test_the_wrong_images_of_a_group_of_objects_follow_its_sizes_and_the_threshold():
    images = boxes(4, small_found=False)
    images.append(ImageBoxes("i99", [], [Detection("cat", [0.3, 0.3, 0.5, 0.5], 0.2)], None, True))
    classes = sized(images)
    ids = [image.image_id for image in images]
    every = np.ones(len(images), dtype=bool)
    small = bg.object_wrong(classes, ids, 0.5, bg.ObjectPart(every, (0,)))
    large = bg.object_wrong(classes, ids, 0.5, bg.ObjectPart(every, (2,)))
    assert small == ["i00", "i01", "i02", "i03"] and large == []  # the weak extra box is under the threshold
    assert bg.object_wrong(classes, ids, 0.1, bg.ObjectPart(every, (2,))) == ["i99"]
    first_two = np.array([True, True, False, False, False])
    assert bg.object_wrong(classes, ids, 0.5, bg.ObjectPart(first_two)) == ["i00", "i01"]


def test_two_versions_are_compared_group_by_group():
    parts = [("x", 0, None), ("y", 1, None), ("z", 2, None)]
    found = {
        0: bg.Measured(20, 20, MEASURED, {"value": 0.4, "low": 0.3, "high": 0.5}),
        1: bg.Measured(4, 4, NOT_ENOUGH_DATA),
        2: bg.Measured(20, 20, MEASURED, {"value": 0.9, "low": 0.8, "high": 1.0}),
    }
    better = {**found, 0: found[2]}
    verdicts = {0: "better", 2: "no_clear_difference"}
    paired = lambda part: {"difference": {"value": part}, "change": verdicts[part]}  # noqa: E731
    rows = bg.compare_rows(parts, found.get, better.get, paired)
    assert [(row["group"], row["status"], row["change"]) for row in rows] == [
        ("x", MEASURED, "better"),
        ("y", NOT_ENOUGH_DATA, None),
        ("z", MEASURED, "no_clear_difference"),
    ]
    assert rows[0]["a"]["value"] == 0.4 and rows[0]["b"]["value"] == 0.9 and "a" not in rows[1]
    assert rows[2]["difference"] == {"value": 2} and "difference" not in rows[1]


def test_a_comparison_marks_an_anomaly_group_of_one_side_as_the_measure_of_one_version_does():
    parts = [("crack", 0, None), ("good", 1, None), ("mixed", 2, None)]
    found = {
        0: bg.Measured(11, 11, MEASURED, {"value": 0.7, "low": 0.5, "high": 0.9}, vs_normal=True),
        1: bg.Measured(15, 15, NOT_ENOUGH_DATA, one_side=True),
        2: bg.Measured(20, 20, MEASURED, {"value": 0.8, "low": 0.6, "high": 0.9}),
    }
    paired = lambda _: {"change": "no_clear_difference"}  # noqa: E731
    rows = bg.compare_rows(parts, found.get, found.get, paired)
    assert [bg.sides_of(found[key]) for key in found] == [{"vs_normal": True}, {"one_side": True}, {}]
    assert rows[0]["vs_normal"] and rows[1]["one_side"]
    assert (
        "one_side" not in rows[0]
        and "vs_normal" not in rows[1]
        and {"one_side", "vs_normal"}.isdisjoint(rows[2])
    )


def test_no_group_gives_a_number_when_the_whole_measure_is_below_its_floor():
    # classes a and b reach the floor, class c has one image too few: a group of a and b alone would pass
    images = answered(15, prefix="x") + [bg.Answered(f"c{n}", "c", "c") for n in range(FLOOR_PER_CLASS - 1)]
    keys = [["ab"]] * 30 + [["c"]] * (FLOOR_PER_CLASS - 1)
    score = lambda chosen: bg.class_measured(images, chosen, RESAMPLES)  # noqa: E731
    parts = bg.image_parts(keys, untagged=False)
    assert bg.group_rows(parts, score, "macro_f1")[0]["status"] == MEASURED
    rows = bg.group_rows(parts, score, "macro_f1", whole=list(range(len(images))))
    assert all(row["status"] == NOT_ENOUGH_DATA and row["reason"] == bg.WHOLE for row in rows)
    assert all("macro_f1" not in row and row["much_worse"] is False for row in rows)
    held = bg.group_rows(parts, score, "macro_f1", withheld=True)  # a headline withheld holds the groups too
    assert all(row["status"] == NOT_ENOUGH_DATA and row["reason"] == bg.WHOLE for row in held)
    compared = bg.compare_rows(parts, score, score, lambda _: {}, list(range(len(images))))
    assert all(row["reason"] == bg.WHOLE and row["change"] is None and "a" not in row for row in compared)


def test_a_group_of_one_class_gives_its_recall_against_the_same_class_on_the_rest():
    good = [bg.Answered(f"g{n}", "a", "a") for n in range(15)] + [
        bg.Answered(f"h{n}", "b", "b") for n in range(15)
    ]
    bad = [bg.Answered(f"w{n}", "a", "b" if n % 5 else "a") for n in range(15)]
    images = good + bad
    keys = [["good"]] * 30 + [["folder_a"]] * 15
    rows = bg.group_rows(
        bg.image_parts(keys, untagged=False),
        lambda chosen: bg.class_measured(images, chosen, RESAMPLES),
        "macro_f1",
        whole=list(range(len(images))),
    )
    folder, plain = rows
    assert folder["value_of"] == bg.RECALL and folder["macro_f1"]["value"] == round(3 / 15, 4)
    assert folder["much_worse"] and folder["rest"]["value"] == 1.0  # the recall of a on the rest
    assert "value_of" not in plain
