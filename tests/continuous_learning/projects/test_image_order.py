import pytest

from continuous_learning.projects.image_order import (
    ImageOrder,
    name_key,
    order_images,
    ranked_ids,
    sort_images,
)
from continuous_learning.projects.image_records import ImageRecord


def record(image_id, name, size=(4, 3), file_bytes=10, added="2026-01-01T00:00:00Z"):
    return ImageRecord(image_id, name, (), ".jpg", "", file_bytes, size[0], size[1], added, "")


def test_a_name_sorts_its_numbers_as_numbers_and_ignores_case():
    names = ["img10.jpg", "IMG2.jpg", "img1.jpg", "a.jpg"]
    assert sorted(names, key=name_key) == ["a.jpg", "img1.jpg", "IMG2.jpg", "img10.jpg"]


@pytest.mark.parametrize(
    ("key", "descending", "expected"),
    [
        ("added", False, ["c", "a", "b"]),
        ("added", True, ["b", "a", "c"]),
        ("name", False, ["b", "c", "a"]),
        ("pixels", True, ["c", "a", "b"]),
        ("bytes", False, ["b", "a", "c"]),
    ],
)
def test_images_follow_the_order_chosen(key, descending, expected):
    records = [
        record("a", "z.jpg", (10, 10), 20, "2026-01-02T00:00:00Z"),
        record("b", "img2.jpg", (5, 5), 5, "2026-01-03T00:00:00Z"),
        record("c", "img10.jpg", (20, 20), 30, "2026-01-01T00:00:00Z"),
    ]
    ordered = sort_images(records, ImageOrder(key, descending), ["a", "b", "c"])
    assert [item.id for item in ordered] == expected


@pytest.mark.parametrize("descending", [False, True])
def test_equal_values_keep_the_import_order_in_both_directions(descending):
    records = [record("b", "x.jpg"), record("c", "x.jpg"), record("a", "x.jpg")]  # a task in another order
    ordered = sort_images(records, ImageOrder("name", descending), ["a", "b", "c"])
    assert [item.id for item in ordered] == ["a", "b", "c"]


def test_the_order_of_a_project_is_built_once_and_again_for_a_new_image_list():
    loaded = {"a": record("a", "z.jpg"), "b": record("b", "a.jpg")}
    order = ImageOrder("name")
    assert ranked_ids(loaded, order) == ["b", "a"]
    assert ranked_ids(loaded, order) is ranked_ids(loaded, order)
    changed = {**loaded, "c": record("c", "0.jpg")}
    assert ranked_ids(changed, order) == ["c", "b", "a"]


def test_some_images_follow_the_order_of_the_whole_project():
    loaded = {key: record(key, name) for key, name in (("a", "c.jpg"), ("b", "a.jpg"), ("c", "b.jpg"))}
    order = ImageOrder("name", True)
    assert [item.id for item in order_images([loaded["b"], loaded["a"]], order, loaded)] == ["a", "b"]
    assert [item.id for item in order_images(list(loaded.values()), order, loaded)] == ["a", "c", "b"]
