import pytest

from continuous_learning.core.errors_labels import InvalidColor, InvalidRequest
from continuous_learning.core.errors_ml import RegionNotFound
from continuous_learning.core.errors_projects import HiddenCharacter
from continuous_learning.ml.curation.regions import (
    REGIONS_FILE,
    SELECTION_ID,
    change_region,
    clean_color,
    clean_name,
    clean_shape,
    keep_selection,
    new_region,
    put_back,
    read_regions,
    remove_region,
)

LASSO = {"kind": "lasso", "points": [[0, 0], [1, 0], [0.5, 1]]}


def test_a_new_region_gets_the_next_number_a_default_name_and_keeps_its_ids_once(tmp_path):
    first = new_region(tmp_path, None, None, None, LASSO, "k:pca", ["a", "b", "a"])
    second = new_region(tmp_path, "Mine", "#AA00FF", 2, None, None, [])
    assert (first["id"], first["name"], first["color"], first["ids"]) == (
        "r1",
        "Region 1",
        "#2f6fed",
        ["a", "b"],
    )
    assert (second["id"], second["color"], second["scope"], second["shape"]) == (
        "r2",
        "#aa00ff",
        2,
        {"kind": "hull", "points": []},
    )
    assert read_regions(tmp_path)[0] == 3 and [item["id"] for item in read_regions(tmp_path)[1]] == [
        "r1",
        "r2",
    ]


def test_the_kept_selection_replaces_the_one_before_and_takes_no_region_number(tmp_path):
    new_region(tmp_path, None, None, None, None, None, ["a"])
    keep_selection(tmp_path, None, ["a", "b", "a"])
    kept = keep_selection(tmp_path, 2, ["c"])
    following, saved = read_regions(tmp_path)
    assert [item["id"] for item in saved] == ["r1", SELECTION_ID] and following == 2
    assert (kept["ids"], kept["scope"], saved[1]["ids"]) == (["c"], 2, ["c"])
    with pytest.raises(RegionNotFound):
        change_region(tmp_path, SELECTION_ID, {"name": "x"})
    with pytest.raises(RegionNotFound):
        remove_region(tmp_path, SELECTION_ID)


def test_a_change_renames_recolours_and_reshapes_without_touching_what_it_leaves_alone(tmp_path):
    region = new_region(tmp_path, "A", None, None, LASSO, "k:pca", ["a", "b"])
    renamed = change_region(tmp_path, region["id"], {"name": "  Bright ones  ", "color": "#00ff00"})
    assert (renamed["name"], renamed["color"], renamed["ids"], renamed["layout"]) == (
        "Bright ones",
        "#00ff00",
        ["a", "b"],
        "k:pca",
    )
    box = {"kind": "box", "points": [[0, 0], [1, 1]]}
    again = change_region(tmp_path, region["id"], {"shape": box, "ids": ["c"], "layout": "k2:umap"})
    assert (again["shape"]["kind"], again["ids"], again["layout"]) == ("box", ["c"], "k2:umap")
    assert change_region(tmp_path, region["id"], {"tag": " left "})["tag"] == "left"
    assert change_region(tmp_path, region["id"], {"tag": None})["tag"] is None
    with pytest.raises(RegionNotFound):
        change_region(tmp_path, "r9", {"name": "x"})


def test_a_delete_gives_the_region_back_and_it_can_be_put_back_with_its_id(tmp_path):
    keep = new_region(tmp_path, "Keep", None, None, None, None, ["a"])
    gone = new_region(tmp_path, "Gone", None, 1, LASSO, "k:pca", ["b"])
    removed = remove_region(tmp_path, gone["id"])
    assert removed == gone and [item["id"] for item in read_regions(tmp_path)[1]] == [keep["id"]]
    with pytest.raises(RegionNotFound):
        remove_region(tmp_path, gone["id"])
    back = put_back(tmp_path, removed)
    assert (
        back["id"] == "r2"
        and back["name"] == "Gone"
        and back["ids"] == ["b"]
        and back["created"] == gone["created"]
    )
    with pytest.raises(InvalidRequest):
        put_back(tmp_path, removed)  # the id is in use again
    with pytest.raises(InvalidRequest):
        put_back(tmp_path, {"id": "../x", "name": "x"})


def test_the_last_delete_removes_the_file_and_a_damaged_file_reads_as_none(tmp_path):
    only = new_region(tmp_path, None, None, None, None, None, ["a"])
    remove_region(tmp_path, only["id"])
    assert not (tmp_path / REGIONS_FILE).exists() and read_regions(tmp_path) == (1, [])
    new_region(tmp_path, None, None, None, None, None, ["a"])
    (tmp_path / REGIONS_FILE).write_text("not json")
    assert read_regions(tmp_path) == (1, [])


@pytest.mark.parametrize(
    "shape",
    [
        {"kind": "star", "points": []},
        {"kind": "box", "points": [[0, 0]]},
        {"kind": "lasso", "points": [[0, "x"]]},
        {"kind": "lasso", "points": [[0, 99]]},
        {"kind": "lasso", "points": [[True, 0]]},
        {"kind": "lasso", "points": [[0, 0]] * 201},
        {"kind": "lasso"},
    ],
)
def test_an_outline_that_is_not_valid_is_refused(shape):
    with pytest.raises(InvalidRequest):
        clean_shape(shape)


def test_names_and_colours_are_checked():
    assert clean_name(None, "Region 1") == "Region 1" and clean_color(None) == "#2f6fed"
    for bad in ("", "   ", "x" * 61):
        with pytest.raises(InvalidRequest):
            clean_name(bad, "")
    assert clean_name("cafe\u0301", "") == "caf\u00e9"
    for hidden in ["a\u202eb", "a\u200bb", "a\u0000b"]:
        with pytest.raises(HiddenCharacter):
            clean_name(hidden, "")
    for bad in ("red", "#AABBCC\n"):
        with pytest.raises(InvalidColor):
            clean_color(bad)
    with pytest.raises(InvalidRequest) as refused:
        clean_name("", "")
    assert refused.value.params == {"fields": "name"}
