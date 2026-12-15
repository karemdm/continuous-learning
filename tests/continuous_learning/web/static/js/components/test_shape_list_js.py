import json

from tests.continuous_learning.web.page_helpers import read_label_css, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_rows_of_the_shapes_list_carry_a_number_and_a_size():
    # issue #630: rows read "pedestrian, pedestrian" with nothing to tell them apart
    shapes = read_static("js", "components", "shape-list.js")
    assert 'class: "shape-meta muted"' in shapes and "ui.boxes.shapes.number" in shapes


def test_the_buttons_of_a_shape_row_are_named_with_its_number_and_the_details_wrap():
    """Two rows of one class had the same eye and "more" names, and the size was cut by an ellipsis (#856)."""
    shapes = read_static("js", "components", "shape-list.js")
    assert 'words("ui.boxes.hide_one", { name, number })' in shapes
    assert 'words("ui.boxes.more_one", { name, number })' in shapes
    assert "title: `${name} ${number}, ${sizeOf(box)}`" in shapes
    css = read_label_css()
    assert ".shape-name { min-inline-size: 0; overflow-wrap: anywhere;" in css
    assert ".shape-meta { display: inline-block;" in css
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("hide_one", "more_one"):
            assert "{number}" in texts[f"ui.boxes.{key}"] and "{number}" in texts[f"ui.shapes.{key}"]
