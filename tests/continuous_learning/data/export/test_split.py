"""Tests of export.split."""

import random

import pytest

from continuous_learning.core.errors_data import SplitShares
from continuous_learning.data.export import split as split_module
from continuous_learning.data.export.split import (
    DEFAULT_SHARES,
    DRIFT_POINTS,
    NO_OBJECT,
    TEST,
    TRAIN,
    VAL,
    Links,
    SplitImage,
    SplitOptions,
    actual_shares,
    batch_groups,
    check_shares,
    class_counts,
    cover_classes,
    empty_parts,
    few_images,
    part_counts,
    split_images,
)


def images(spec, batch_size=1):
    """``spec`` is class -> count; every ``batch_size`` images of a class share an import batch."""
    found = []
    for name, count in spec.items():
        for number in range(count):
            found.append(SplitImage(f"{name}{number:04d}", (name,), f"{name}-b{number // batch_size}"))
    return found


def part_of(split):
    return {image_id: part for part, ids in split.parts.items() for image_id in ids}


def test_the_default_shares_are_70_15_15():
    split = split_images(images({"a": 100}), SplitOptions())
    assert [len(split.parts[part]) for part in (TRAIN, VAL, TEST)] == [70, 15, 15]


def test_the_same_seed_and_labels_give_the_same_split_whatever_the_order():
    items = images({"a": 40, "b": 25, "c": 9})
    shuffled = list(items)
    random.Random(3).shuffle(shuffled)
    first = split_images(items, SplitOptions(seed=7))
    assert split_images(shuffled, SplitOptions(seed=7)) == first
    assert split_images(items, SplitOptions(seed=8)) != first


def test_every_class_is_spread_by_the_shares_when_stratified():
    items = images({"a": 200, "b": 40, "c": 20})
    counts = part_counts(split_images(items, SplitOptions(shares=(60, 20, 20))), items)
    for name, total in (("a", 200), ("b", 40), ("c", 20)):
        assert counts[TRAIN][name] == total * 3 // 5
        assert counts[VAL][name] == counts[TEST][name] == total // 5


def test_without_stratification_only_the_totals_follow_the_shares():
    items = images({"a": 50, "b": 50})
    split = split_images(items, SplitOptions(stratify=False))
    assert [len(split.parts[part]) for part in (TRAIN, VAL, TEST)] == [70, 15, 15]


def test_near_copies_stay_in_one_part():
    items = [SplitImage(f"i{n:03d}", ("a",), f"f{n}", near=f"g{n // 4}") for n in range(80)]
    split = split_images(items, SplitOptions())
    parts = part_of(split)
    for group in range(20):
        assert len({parts[f"i{n:03d}"] for n in range(group * 4, group * 4 + 4)}) == 1
    assert split.units == 20


def test_an_import_batch_stays_in_one_part():
    items = images({"a": 60, "b": 60}, batch_size=3)
    for index, item in enumerate(items):  # batches that mix both classes
        items[index] = SplitImage(item.image_id, item.classes, f"b{index % 40}")
    parts = part_of(split_images(items, SplitOptions()))
    for batch in range(40):
        assert len({parts[item.image_id] for item in items if item.batch == f"b{batch}"}) == 1


def test_grouping_can_be_turned_off():
    items = [SplitImage(f"i{n:03d}", ("a",), "f", near="g") for n in range(20)]
    assert split_images(items, SplitOptions()).units == 1
    assert split_images(items, SplitOptions(group=False)).units == 20


def test_a_class_folder_and_a_flat_folder_are_not_kept_together():
    by_class = images({"a": 10, "b": 10}, batch_size=10)  # one folder per class
    assert batch_groups(by_class, (70, 15, 15)) == []
    flat = [SplitImage(f"i{n:03d}", ("ab"[n % 2],), "all") for n in range(100)]
    assert batch_groups(flat, (70, 15, 15)) == []
    assert len(split_images(flat, SplitOptions()).parts[VAL]) == 15


def test_the_images_kept_to_measure_are_left_out_by_default():
    items = [*images({"a": 20}), SplitImage("m1", ("a",), "x", measure=True)]
    split = split_images(items, SplitOptions())
    assert "m1" not in part_of(split)


def test_the_images_kept_to_measure_go_to_test_only_with_their_near_copies():
    items = [
        *images({"a": 20}),
        *(SplitImage(f"m{n}", ("a",), "x", measure=True) for n in range(5)),
        SplitImage("copy", ("a",), "y", near="m0"),
        SplitImage("m0x", ("a",), "z", near="m0", measure=True),
    ]
    for seed in range(5):
        parts = part_of(split_images(items, SplitOptions(seed=seed, measure=True)))
        assert all(parts[f"m{n}"] == TEST for n in range(5)) and parts["m0x"] == TEST
    parts = part_of(split_images(items, SplitOptions(measure=True)))
    assert parts["copy"] == TEST


def test_the_images_kept_to_measure_go_to_test_even_without_a_test_share():
    items = [*images({"a": 10}), SplitImage("m", ("a",), "x", measure=True)]
    split = split_images(items, SplitOptions(shares=(80, 20, 0), measure=True))
    assert split.parts[TEST] == ("m",)


def test_a_tiny_class_does_not_break_the_split_and_is_warned():
    items = images({"a": 50, "rare": 2})
    split = split_images(items, SplitOptions())
    assert sum(len(ids) for ids in split.parts.values()) == 52
    warnings = few_images(part_counts(split, items), ["a", "rare"], (70, 15, 15))
    assert {(name, part) for name, part, _ in warnings} >= {("rare", VAL), ("rare", TEST)}
    assert all(name == "rare" or count < 3 for name, _, count in warnings)


def test_a_part_without_a_share_is_empty_and_not_warned():
    items = images({"a": 10})
    split = split_images(items, SplitOptions(shares=(80, 20, 0)))
    assert split.parts[TEST] == ()
    assert few_images(part_counts(split, items), ["a"], (80, 20, 0)) == [("a", VAL, 2)]


def test_an_empty_type_gives_three_empty_parts():
    split = split_images([], SplitOptions())
    assert split.parts == {TRAIN: (), VAL: (), TEST: ()} and split.units == 0
    assert few_images(part_counts(split, []), [], (70, 15, 15)) == []


def test_images_with_several_classes_and_without_any_are_split():
    items = [SplitImage(f"i{n:03d}", ("a", "b") if n % 3 else (), f"f{n}") for n in range(60)]
    counts = part_counts(split_images(items, SplitOptions()), items)
    assert counts[TRAIN][NO_OBJECT] + counts[VAL][NO_OBJECT] + counts[TEST][NO_OBJECT] == 20
    assert counts[VAL]["a"] == counts[VAL]["b"] >= 3


def test_an_image_given_twice_counts_once():
    item = SplitImage("i1", ("a",), "f")
    assert split_images([item, item], SplitOptions()).parts[TRAIN] == ("i1",)


@pytest.mark.parametrize("shares", [(70, 15, 10), (0, 50, 50), (110, -5, -5), (50, 50)])
def test_wrong_shares_are_refused(shares):
    with pytest.raises(SplitShares) as caught:
        check_shares(shares)
    assert caught.value.code == "split_shares"


def test_the_links_join_units_to_their_smallest_id():
    links = Links(["c", "b", "a", "d"])
    links.join(["c", "d"])
    links.join(["b", "c"])
    assert {links.find(key) for key in "bcd"} == {"b"} and links.find("a") == "a"


def box_images(count, with_objects):
    """``count`` images of boxes: the first ``with_objects`` show a class, the others have no object."""
    return [
        SplitImage(f"b{number:02d}", ("car",) if number < with_objects else (), f"b{number}")
        for number in range(count)
    ]


@pytest.mark.parametrize("seed", range(8))
def test_a_ten_image_boxes_set_gives_every_part_an_image_with_objects(seed):
    split = split_images(box_images(10, 4), SplitOptions(seed=seed))
    by_id = {item.image_id: item for item in box_images(10, 4)}
    for part in (TRAIN, VAL, TEST):
        assert any(by_id[key].classes for key in split.parts[part])


@pytest.mark.parametrize("seed", range(8))
def test_the_images_kept_to_measure_do_not_take_a_whole_class_to_test(seed):
    found = [
        SplitImage(f"{name}{number}", (name,), f"{name}{number}", None, number == 0)
        for name in ("a", "b")
        for number in range(4)
    ]
    split = split_images(found, SplitOptions(seed=seed, measure=True))
    counts = part_counts(split, found)
    for part in (TRAIN, VAL, TEST):
        assert counts[part]["a"] >= 1 and counts[part]["b"] >= 1
    assert all(part_of(split)[f"{name}0"] == TEST for name in ("a", "b"))


def test_a_class_that_cannot_be_spread_is_reported_as_empty_in_a_part():
    found = [SplitImage(f"c{number}", ("c",), "f", "same") for number in range(4)]
    split = split_images(found, SplitOptions())
    counts = part_counts(split, found)
    assert empty_parts(counts, ["c"], DEFAULT_SHARES) in (
        [("c", VAL), ("c", TEST)],
        [("c", TRAIN), ("c", TEST)],
        [("c", TRAIN), ("c", VAL)],
    )
    assert empty_parts(counts, ["c"], (100, 0, 0)) == []


def test_covering_the_classes_keeps_the_same_split_for_the_same_seed():
    found = box_images(10, 4)
    first = split_images(found, SplitOptions(seed=3))
    again = split_images(list(reversed(found)), SplitOptions(seed=3))
    assert first == again


def test_covering_counts_the_classes_of_each_part_once_whatever_the_number_of_classes(monkeypatch):
    names = [f"k{number:02d}" for number in range(40)]
    placed = {
        part: [[SplitImage(f"{part}-{name}", (name,), part)] for name in names] for part in (TRAIN, VAL, TEST)
    }
    calls = []
    monkeypatch.setattr(split_module, "class_counts", lambda items: calls.append(1) or class_counts(items))
    cover_classes(placed, {name: 30 for name in names}, [TRAIN, VAL, TEST], (0, DEFAULT_SHARES))
    assert len(calls) == 3


def skewed_images():
    """Many images of two common classes and 30 rare classes of three images each."""
    found = images({"common": 60, "usual": 40})
    for number in range(30):
        found += images({f"rare{number:02d}": 3})
    return found


def test_covering_rare_classes_keeps_the_shares_within_the_drift():
    found = skewed_images()
    split = split_images(found, SplitOptions())
    total = len(found)
    for part, share in zip((TRAIN, VAL, TEST), DEFAULT_SHARES, strict=True):
        assert abs(len(split.parts[part]) - total * share / 100) <= total * DRIFT_POINTS / 100 + 1


def test_covering_moves_nothing_when_the_classes_are_already_spread():
    found = images({"a": 40, "b": 40})
    covered = split_images(found, SplitOptions())
    plain = split_images(found, SplitOptions(stratify=False))
    assert [len(covered.parts[part]) for part in (TRAIN, VAL, TEST)] == [56, 12, 12]
    assert len(plain.parts[TRAIN]) == 56


def test_the_actual_shares_are_the_images_of_each_part_in_percent():
    split = split_images(images({"a": 100, "b": 100}), SplitOptions(stratify=False, group=False))
    assert actual_shares(split) == {TRAIN: 70, VAL: 15, TEST: 15}
    assert actual_shares(split_images([], SplitOptions())) == {TRAIN: 0, VAL: 0, TEST: 0}
