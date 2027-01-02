# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_css

from continuous_learning.core.errors import texts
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
        ("components", "shapes", "shape-list.js"),
        LIST
        + "return rows.map((row) => [row.querySelector('.shape-meta').className, row.querySelector('.shape-meta').textContent]);",
    )
    assert shown == [
        ["shape-meta muted", "ui.boxes.shapes.number|1 · 10×20"],
        ["shape-meta muted", "ui.boxes.shapes.number|2 · 30×40"],
    ]


@needs_node
def test_a_suggestion_on_a_frame_of_a_video_shows_its_track():
    shown = dom_run(
        ("components", "shapes", "shape-list.js"),
        LIST
        + """
        list.update([], null, null, [{ id: "s1", class_id: "c1", w: 5, h: 6, level: "likely", track: 3 }]);
        const row = list.element.querySelector(".shape-row.is-suggestion");
        return [row.querySelector(".shape-meta").textContent, row.getAttribute("aria-label")];
        """,
    )
    assert shown == ["5×6 · ui.boxes.track.mark|3", "ui.boxes.track.named|3, a box"]


@needs_node
def test_the_buttons_of_a_shape_row_are_named_with_its_number():
    """Two rows of one class had the same eye and button names."""
    shown = dom_run(
        ("components", "shapes", "shape-list.js"),
        LIST
        + """
        return rows.map((row) => [row.querySelector(".shape-eye").getAttribute("aria-label"),
          row.querySelector(".shape-remove").getAttribute("aria-label"), row.querySelector(".shape-name").title]);
        """,
    )
    assert shown[1] == [
        "ui.boxes.hide_one|pedestrian|ui.boxes.shapes.number|2",
        "ui.boxes.delete_one|pedestrian|ui.boxes.shapes.number|2",
        "pedestrian ui.boxes.shapes.number|2, 30×40",
    ]
    assert shown[0][0] != shown[1][0] and shown[0][1] != shown[1][1]


def test_the_details_of_a_shape_row_wrap_and_every_language_names_the_number():
    # the stylesheet and the text files: no runtime equivalent in Node
    css = read_label_css()
    assert ".shape-name { min-inline-size: 0; overflow-wrap: anywhere;" in css
    assert ".shape-meta { display: block;" in css
    assert ".shape-meta > span { white-space: nowrap; }" in css  # a detail such as "2 pieces" never splits
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("hide_one", "duplicate_one", "delete_one"):
            assert "{number}" in texts[f"ui.boxes.{key}"] and "{number}" in texts[f"ui.shapes.{key}"]


@needs_node
def test_a_row_shows_its_actions_as_buttons_and_the_head_deletes_every_box():
    """The row menu held one or two actions, and Delete all sat alone in a menu of the bottom bar."""
    shown = dom_run(
        ("components", "shapes", "shape-list.js"),
        """
        const words = (key, params = {}) => [key, ...Object.values(params)].join("|");
        const calls = [];
        const noop = () => {};
        const list = mod.createShapeList({ classOf: (id) => ({ id, name: "cat", color: "#f00" }), describe: () => "a box", sizeOf: () => "1×1",
          onSelect: () => calls.push("select"), onHover: noop, onDelete: (id, guess) => calls.push(`delete ${id} ${guess}`), onPresent: noop,
          onDuplicate: (id) => calls.push(`duplicate ${id}`), onFlag: noop, onVisibility: noop, onDeleteAll: () => calls.push("all"), words });
        list.update([{ id: "a", class_id: "c1", w: 1, h: 1 }], null, null, [{ id: "g", class_id: "c1", bbox: [0, 0, 1, 1], level: "likely" }]);
        const [own, guess] = list.element.querySelectorAll(".shape-row");
        const names = (row) => [...row.querySelectorAll(".shape-actions button")].map((button) => button.getAttribute("aria-label").split("|")[0]);
        own.querySelector(".shape-copy").click();
        own.querySelector(".shape-remove").click();
        guess.querySelector(".shape-reject").click();
        const all = list.element.querySelector(".shape-delete-all");
        all.click();
        const head = [all.getAttribute("aria-label"), all.disabled, all.textContent.split("|")[0], all.hidden];
        list.update([], null);
        return { own: names(own), guess: names(guess), calls, head, empty: [all.disabled, all.hidden] };
        """,
    )
    assert shown["own"] == ["ui.boxes.duplicate_one", "ui.boxes.delete_one"]
    assert shown["guess"] == ["ui.boxes.reject_one"]
    # a button never chooses its row
    assert shown["calls"] == ["duplicate a", "delete a false", "delete g true", "all"]
    # in words, not a second trash icon over the trash of the rows; gone when there is nothing to delete
    assert shown["head"] == ["ui.boxes.delete_all|1", False, "ui.boxes.delete_all_short", False]
    assert shown["empty"] == [True, True]


@needs_node
def test_the_head_has_no_delete_all_button_without_its_handler():
    shown = dom_run(
        ("components", "shapes", "shape-list.js"),
        LIST + "return list.element.querySelector('.shape-delete-all') === null;",
    )
    assert shown is True


@needs_node
def test_an_empty_list_says_it_once_and_a_no_object_image_says_so():
    shown = dom_run(
        ("components", "shapes", "shape-list.js"),
        LIST
        + """
        const empty = list.element.querySelector(".shape-list-empty");
        const title = list.element.querySelector(".shape-list-title");
        const eye = () => list.element.querySelector(".shape-head-actions button").getAttribute("aria-label");
        const full = [title.hidden, empty.hidden, eye()];
        list.update([], null, { complete: false, absent: [] });
        const fresh = [title.hidden, empty.textContent];
        list.update([], null, { complete: true, absent: [] });
        const done = empty.textContent;
        globalThis.matchMedia = (query) => ({ matches: true, media: query, addEventListener() {}, removeEventListener() {} });
        list.update([], null, { complete: false, absent: [] });
        return { full, fresh, done, touch: empty.textContent };
        """,
    )
    assert shown["full"] == [False, True, "ui.boxes.hide_all"]
    assert shown["fresh"] == [True, "ui.boxes.shapes.empty"]
    assert shown["done"] == "ui.boxes.shapes.empty_no_object"
    assert shown["touch"] == "ui.boxes.shapes.empty_touch"  # a touch screen has no key to name
    for lang in ("pt", "en"):
        words = texts(lang)
        assert all("(" not in words[f"ui.{kind}.shapes.empty_touch"] for kind in ("boxes", "shapes"))


@needs_node
def test_several_selected_rows_are_marked_counted_in_the_title_and_ctrl_or_shift_extend_the_selection():
    shown = dom_run(
        ("components", "shapes", "shape-list.js"),
        """
        const words = (key, params = {}) => [key, ...Object.values(params)].join("|");
        const noop = () => {};
        const chosen = [];
        const list = mod.createShapeList({ classOf: (id) => ({ id, name: "pedestrian", color: "#f00" }), describe: () => "a box", sizeOf: () => "",
          onSelect: (...args) => chosen.push(args), onHover: noop, onDelete: noop, onPresent: noop, onDuplicate: noop, onFlag: noop, onVisibility: noop, words });
        list.update([{ id: "a", class_id: "c1" }, { id: "b", class_id: "c1" }, { id: "c", class_id: "c1" }], ["a", "c"]);
        const rows = [...list.element.querySelectorAll(".shape-row")];
        const click = (row, extra) => row.dispatchEvent(Object.assign(new Event("click", { bubbles: true }), { ctrlKey: false, metaKey: false, shiftKey: false }, extra));
        click(rows[1], { ctrlKey: true });
        click(rows[1], { shiftKey: true });
        click(rows[1], {});
        return {
          marked: rows.map((row) => row.getAttribute("aria-selected")),
          title: list.element.querySelector(".shape-list-title").textContent,
          multi: list.element.querySelector(".shape-list").getAttribute("aria-multiselectable"),
          chosen,
        };
        """,
    )
    assert shown["marked"] == ["true", "false", "true"]
    assert shown["title"] == "ui.boxes.shapes.count|3 · ui.boxes.shapes.selected|2"
    assert shown["multi"] == "true"
    assert shown["chosen"] == [["b", False, "toggle"], ["b", False, "range"], ["b", False, None]]
