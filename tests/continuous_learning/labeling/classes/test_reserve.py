"""Tests of the draw of the labelled images kept to measure."""

from continuous_learning.labeling.classes.reserve import (
    NO_CLASS,
    SHARE_MAX,
    SHARE_MIN,
    choose_reserved,
    default_seed,
    share_count,
)


def test_a_class_gives_its_share_but_never_all_its_images():
    assert [share_count(size, 20) for size in (0, 1, 2, 5, 10, 100)] == [0, 0, 1, 1, 2, 20]
    assert share_count(2, SHARE_MAX) == 1 and share_count(3, SHARE_MIN) == 1 and share_count(4, 90) == 3


def test_the_draw_is_stratified_by_class():
    items = [(f"a{n}", "A") for n in range(10)] + [(f"b{n}", "B") for n in range(4)] + [("c0", "C")]
    chosen = choose_reserved(items, 50, seed=3)
    assert sum(1 for item in chosen if item.startswith("a")) == 5
    assert sum(1 for item in chosen if item.startswith("b")) == 2
    assert not any(item.startswith("c") for item in chosen)  # a class of one image keeps it to teach


def test_the_draw_does_not_depend_on_the_order_and_changes_with_the_seed():
    items = [(f"a{n}", "A") for n in range(20)]
    first = choose_reserved(items, 30, seed=1)
    assert choose_reserved(list(reversed(items)), 30, seed=1) == first
    assert choose_reserved(items, 30, seed=2) != first
    assert first == sorted(first) and len(first) == 6


def test_images_without_a_class_are_drawn_together():
    items = [(f"x{n}", NO_CLASS) for n in range(4)]
    assert len(choose_reserved(items, 50, seed=0)) == 2


def test_the_seed_of_a_project_is_stable_and_differs_between_projects():
    assert default_seed("p0001") == default_seed("p0001") != default_seed("p0002")
