import pytest

from continuous_learning.data.importing.reference_split import (
    MEASURE_ALL,
    TEACH_ALL,
    TEACH_SOME,
    Labelled,
    choose_taught,
    default_seed,
    group_of,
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


@pytest.mark.parametrize("project", ["p0001", "p0002"])
def test_the_default_seed_is_stable_and_belongs_to_the_project(project):
    assert default_seed(project) == default_seed(project)
    assert 0 <= default_seed(project) < 2**32
    assert default_seed("p0001") != default_seed("p0002")


def test_an_embedding_group_replaces_the_folder_and_the_folder_stays_without_one():
    near = {"i1": "i0", "i0": "i0"}
    assert group_of("i1", "MT_Crack/Imgs", near) == "near:i0"
    assert group_of("i9", "MT_Crack/Imgs", near) == "MT_Crack/Imgs"
    assert group_of("i1", "MT_Crack/Imgs", None) == "MT_Crack/Imgs"


def test_with_embedding_groups_near_copies_are_not_all_drawn_from_one_folder():
    # one class folder (the whole class, as in Magnetic Tile) with three near-duplicate groups of 4
    near = {f"i{n}": f"g{n // 4}" for n in range(12)}
    found = [Labelled(f"i{n}", "c1", group_of(f"i{n}", "c1/Imgs", near)) for n in range(12)]
    taught = choose_taught(found, TEACH_SOME, 3, 5)
    assert {near[image_id] for image_id in taught} == {"g0", "g1", "g2"}
    assert choose_taught(list(reversed(found)), TEACH_SOME, 3, 5) == taught
