import pytest

from continuous_learning.data.importing.reference_split import (
    KEEP_TO_MEASURE,
    MEASURE_ALL,
    MEASURE_FLOOR,
    TEACH_ALL,
    TEACH_SOME,
    Labelled,
    Tagged,
    choose_taught,
    choose_taught_sets,
    examples_of,
    group_of,
    name_sets,
    plan_sets,
)


def items(spec):
    """Labelled images of ``spec``: {class: {group: count}}."""
    found = []
    for class_id, groups in spec.items():
        for group, count in groups.items():
            found.extend(Labelled(f"{class_id}-{group}-{n}", class_id, group) for n in range(count))
    return found


def test_teaching_from_a_few_takes_the_same_number_of_each_class_or_all_of_a_small_class():
    found = items({"c1": {"a": 30}, "c2": {"a": 4}, "c3": {"a": 12}})
    taught = choose_taught(found, TEACH_SOME, 10, 7)
    per_class = {c: sum(1 for i in taught if i.startswith(c)) for c in ("c1", "c2", "c3")}
    assert per_class == {"c1": 10, "c2": 4, "c3": 10}


SHAPES = {  # images by the set of classes they show (circle is the most common)
    frozenset({"circle", "square"}): 4,
    frozenset({"circle", "triangle"}): 5,
    frozenset({"square", "triangle"}): 3,
    frozenset({"circle", "square", "triangle"}): 9,
    frozenset({"circle"}): 1,
    frozenset({"triangle"}): 1,
}


def tagged(sets, group="g"):
    return [
        Tagged(f"{'+'.join(sorted(members))}-{n}", frozenset(members), group)
        for members, count in sets.items()
        for n in range(count)
    ]


@pytest.mark.parametrize("per_class", [1, 3, 5, 10, 20])
def test_when_an_image_shows_several_classes_every_class_gets_its_examples(per_class):
    """With the rarest class drawn alone, circle (the most common) could get fewer than N."""
    taught = choose_taught_sets(tagged(SHAPES), TEACH_SOME, per_class, 2069242429, {})
    for name in ("circle", "square", "triangle"):
        available = sum(count for members, count in SHAPES.items() if name in members)
        got = sum(1 for image in taught if name in image.split("-")[0].split("+"))
        assert got >= min(per_class, available), (name, got)
    plan = plan_sets(SHAPES, per_class, {})
    assert len(taught) == sum(plan.values())  # the preview counts the same as the draw


def test_images_that_bring_examples_to_classes_still_short_come_first():
    plan = plan_sets(SHAPES, 3, {})
    assert plan == {frozenset({"circle", "square", "triangle"}): 3}  # three images give each class its 3
    alone = plan_sets({frozenset({"a"}): 5, frozenset({"a", "b"}): 5, frozenset({"b"}): 5}, 2, {})
    assert alone == {frozenset({"a", "b"}): 2}
    sets = {frozenset({"a"}): 1, frozenset({"a", "b"}): 2, frozenset({"b", "c"}): 9, frozenset({"c"}): 9}
    full = plan_sets(sets, 2, {})
    assert full == {frozenset({"a", "b"}): 2, frozenset({"c"}): 2}  # c avoids b, which already has its 2
    nothing = plan_sets({frozenset(): 7, frozenset({"a"}): 1}, 3, {})
    assert nothing == {frozenset(): 3, frozenset({"a"}): 1}  # the images with no object are drawn apart


def test_the_draw_of_sets_is_reproducible_and_spread_over_groups():
    found = tagged(SHAPES, "x")[:12] + tagged(SHAPES, "y")[12:]
    first = choose_taught_sets(found, TEACH_SOME, 5, 11, {})
    assert first == choose_taught_sets(list(reversed(found)), TEACH_SOME, 5, 11, {})
    assert choose_taught_sets(found, TEACH_ALL, 5, 11, {}) == {item.image_id for item in found}
    assert choose_taught_sets(found, MEASURE_ALL, 5, 11, {}) == set()


def test_the_split_an_export_made_is_kept_and_only_the_images_with_no_role_are_drawn():
    roles = ["teach"] * 7 + ["measure"] * 20 + [None] * 12
    found = [Tagged(f"{role}-{n}", frozenset({"a"}), "g", role) for n, role in enumerate(roles)]
    chosen = choose_taught_sets(found, TEACH_SOME, 3, 5, {})
    assert {f"teach-{n}" for n in range(7)} <= chosen  # the images that teach still teach
    assert not any(image.startswith("measure") for image in chosen)  # the others never do
    assert len([image for image in chosen if image.startswith("None")]) == 3  # the rest is drawn
    assert choose_taught_sets(found, MEASURE_ALL, 3, 5, {}) == set()
    assert choose_taught_sets(found, TEACH_ALL, 3, 5, {}) == {
        i.image_id for i in found if i.role != "measure"
    }


@pytest.mark.parametrize(("images", "taught"), [(15, 5), (18, 5), (22, 9), (30, 10)])
def test_boxes_keep_the_margin_above_the_floor_as_classification_does(images, taught):
    found = [Tagged(f"{name}{n}", frozenset({name}), "f") for name in ("a", "b") for n in range(images)]
    chosen = choose_taught_sets(found, TEACH_SOME, 10, 3, {}, KEEP_TO_MEASURE)
    assert [sum(1 for i in chosen if i.startswith(name)) for name in ("a", "b")] == [taught, taught]
    assert plan_sets({frozenset({"a"}): images}, 10, {}) == {frozenset({"a"}): min(10, images)}  # no margin


def test_the_sets_of_a_preview_follow_the_order_of_the_names():
    sets = name_sets([["b", "a"], ["a"], ["a", "b", "a"]], ["a", "b"])
    assert [(item.names, item.images) for item in sets] == [(("a", "b"), 2), (("a",), 1)]


def test_the_other_two_purposes_teach_with_everything_or_nothing():
    found = items({"c1": {"a": 5}, "c2": {"a": 5}})
    assert choose_taught(found, TEACH_ALL, 1, 7) == {item.image_id for item in found}
    assert choose_taught(found, MEASURE_ALL, 1, 7) == set()


def test_the_draw_is_reproducible_and_does_not_depend_on_the_order_of_the_files():
    found = items({"c1": {"a": 20, "b": 20}, "c2": {"a": 20}})
    first = choose_taught(found, TEACH_SOME, 5, 7)
    assert choose_taught(list(reversed(found)), TEACH_SOME, 5, 7) == first
    assert choose_taught(found, TEACH_SOME, 5, 8) != first  # another seed, another draw


def test_the_examples_of_a_class_are_spread_over_its_groups():
    found = items({"c1": {"a": 50, "b": 50, "c": 50}})
    taught = choose_taught(found, TEACH_SOME, 9, 3)
    groups = {i.split("-")[1] for i in taught}
    assert len(taught) == 9 and groups == {"a", "b", "c"}
    assert sorted(sum(1 for i in taught if f"-{g}-" in i) for g in groups) == [3, 3, 3]
    few = choose_taught(items({"c1": {"a": 1, "b": 20}}), TEACH_SOME, 5, 3)
    assert len(few) == 5 and sum(1 for i in few if "-a-" in i) == 1  # a small group gives what it has


def test_an_embedding_group_replaces_the_folder_and_the_folder_stays_without_one():
    near = {"i1": "i0", "i0": "i0"}
    assert group_of("i1", "MT_Crack/Imgs", near) == "near:i0"
    assert group_of("i9", "MT_Crack/Imgs", near) == "MT_Crack/Imgs"
    assert group_of("i1", "MT_Crack/Imgs", None) == "MT_Crack/Imgs"


def test_a_near_duplicate_group_teaches_whole_or_is_kept_whole_to_measure():
    # one class folder of ten pictures, each with three near-copies (a burst or a video)
    near = {f"i{n}": f"g{n // 3}" for n in range(30)}
    found = [Labelled(f"i{n}", "c1", group_of(f"i{n}", "c1/Imgs", near)) for n in range(30)]
    taught = choose_taught(found, TEACH_SOME, 10, 5, KEEP_TO_MEASURE)
    touched = {near[image_id] for image_id in taught}
    measurable = [i for i in near if i not in taught and near[i] not in touched]
    assert len(taught) == 10 and len(touched) == 4 and len(measurable) == 18
    assert choose_taught(list(reversed(found)), TEACH_SOME, 10, 5, KEEP_TO_MEASURE) == taught


@pytest.mark.parametrize(
    ("images", "per_class", "taught"),
    [(20, 10, 7), (23, 10, 10), (16, 10, 5), (15, 10, 5), (14, 10, 10), (60, 50, 47), (12, 1, 1)],
)
def test_a_class_that_can_spare_them_keeps_a_margin_above_the_floor_to_measure(images, per_class, taught):
    assert examples_of(images, per_class, KEEP_TO_MEASURE) == taught
    assert examples_of(images, per_class, 0) == min(per_class, images)


def test_the_default_import_of_twenty_per_class_keeps_more_than_the_floor_to_measure():
    found = items({"c1": {"a": 20}, "c2": {"a": 20}, "c3": {"a": 30}})
    taught = choose_taught(found, TEACH_SOME, 10, 7, KEEP_TO_MEASURE)
    per_class = {c: sum(1 for i in taught if i.startswith(c)) for c in ("c1", "c2", "c3")}
    assert per_class == {"c1": 7, "c2": 7, "c3": 10}
    assert KEEP_TO_MEASURE > MEASURE_FLOOR
