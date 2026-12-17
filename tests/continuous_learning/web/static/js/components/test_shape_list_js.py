# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_css

from continuous_learning.web.pages import STATIC_DIR

# two boxes of one class; the words show their key and the values they were given
LIST = """
const words = (key, params = {}) => [key, ...Object.values(params)].join("|");
const noop = () => {};
const list = mod.createShapeList({ classOf: (id) => ({ id, name: "pedestrian", color: "#f00" }), describe: () => "a box", sizeOf: (box) => `${box.w}×${box.h}`,
  onSelect: noop, onHover: noop, onDelete: noop, onPresent: noop, onDuplicate: noop, onFlag: noop, onVisibility: noop, words });
list.update([{ id: "a", class_id: "c1", w: 10, h: 20 }, { id: "b", class_id: "c1", w: 30, h: 40 }], null);
const rows = [...list.element.querySelectorAll(".shape-row")];
"""


@needs_node
def test_the_rows_of_the_shapes_list_carry_a_number_and_a_size():
    # rows read "pedestrian, pedestrian" with nothing to tell them apart
    shown = dom_run(
        ("components", "shape-list.js"),
        LIST
        + "return rows.map((row) => [row.querySelector('.shape-meta').className, row.querySelector('.shape-meta').textContent]);",
    )
    assert shown == [
        ["shape-meta muted", "ui.boxes.shapes.number|1 · 10×20"],
        ["shape-meta muted", "ui.boxes.shapes.number|2 · 30×40"],
    ]


@needs_node
def test_the_buttons_of_a_shape_row_are_named_with_its_number():
    """Two rows of one class had the same eye and "more" names."""
    shown = dom_run(
        ("components", "shape-list.js"),
        LIST
        + """
        return rows.map((row) => [row.querySelector(".shape-eye").getAttribute("aria-label"),
          row.querySelector(".shape-more button").getAttribute("aria-label"), row.querySelector(".shape-name").title]);
        """,
    )
    assert shown[1] == [
        "ui.boxes.hide_one|pedestrian|ui.boxes.shapes.number|2",
        "ui.boxes.more_one|pedestrian|ui.boxes.shapes.number|2",
        "pedestrian ui.boxes.shapes.number|2, 30×40",
    ]
    assert shown[0][0] != shown[1][0] and shown[0][1] != shown[1][1]


def test_the_details_of_a_shape_row_wrap_and_every_language_names_the_number():
    # the stylesheet and the text files: no runtime equivalent in Node
    css = read_label_css()
    assert ".shape-name { min-inline-size: 0; overflow-wrap: anywhere;" in css
    assert ".shape-meta { display: inline-block;" in css
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("hide_one", "more_one"):
            assert "{number}" in texts[f"ui.boxes.{key}"] and "{number}" in texts[f"ui.shapes.{key}"]
