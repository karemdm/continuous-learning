# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "grid", "grid-cells.js")

I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
PREFIXES = ("ui.boxes.count", "ui.shapes.count", "ui.status.")
WORDS = json.dumps({key: text for key, text in texts("en").items() if key.startswith(PREFIXES)})

SETUP = """
const classes = new Map([["c1", { id: "c1", name: "cat", color: "#f00" }]]);
const image = { id: "i1", name: "cat.jpg", boxes: 2, complete: false, status: "in_progress" };
"""


@needs_node
def test_a_tile_speaks_of_shapes_for_segmentation_and_of_boxes_otherwise():
    shown = dom_run(
        MODULE,
        "globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ("
        + WORDS
        + ") });\nawait (await import("
        + I18N_URL
        + """)).setLanguage("en", false);
        """
        + SETUP
        + """
        return [mod.describeImage(image, classes, false), mod.describeImage(image, classes, true)];
        """,
    )
    boxes, shapes = shown
    assert boxes.startswith("2 boxes") and shapes.startswith("2 shapes")


@needs_node
def test_a_tile_with_boxes_shows_a_count_chip_hidden_from_screen_readers_and_an_unmarked_one_does_not():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const marked = mod.buildCell(image, 4, classes, false);
        const plain = mod.buildCell({ id: "i2", name: "b.jpg" }, 5, classes, false);
        const chip = marked.querySelector(".thumb-marks-boxes");
        return {
          count: chip.textContent, hidden: chip.getAttribute("aria-hidden"),
          spoken: marked.querySelector(".thumb-marks .sr-only").textContent,
          index: marked.getAttribute("data-index"),
          plain: [plain.querySelector(".thumb-marks"), plain.classList.contains("has-marks")],
        };
        """,
    )
    assert shown["count"] == "2" and shown["hidden"] == "true" and shown["index"] == "4"
    assert shown["spoken"] != ""
    assert shown["plain"] == [None, False]


@needs_node
def test_a_placeholder_keeps_the_place_of_an_image_not_read():
    shown = dom_run(
        MODULE,
        """
        const cell = mod.pendingCell(7);
        return [cell.classList.contains("is-pending"), cell.getAttribute("role"),
          cell.getAttribute("aria-busy"), cell.getAttribute("aria-selected"), cell.getAttribute("data-index")];
        """,
    )
    assert shown == [True, "option", "true", "false", "7"]


@needs_node
def test_a_tile_shows_a_placeholder_until_its_picture_loads_and_a_broken_one_after_a_second_failure():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const cell = mod.buildCell(image, 0, classes, false);
        const picture = cell.querySelector(".thumb-img");
        const start = cell.classList.contains("is-loading");
        picture.dispatchEvent(new Event("load"));
        const loaded = cell.classList.contains("is-loading");
        picture.dispatchEvent(new Event("error"));  // no src yet: nothing to ask again
        return [start, loaded, cell.classList.contains("is-broken"), cell.classList.contains("is-loading")];
        """,
    )
    assert shown == [True, False, True, False]


@needs_node
def test_a_box_suggestion_joins_the_marks_chip_and_a_class_suggestion_keeps_its_own_chip():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const guess = { class_id: "c1", level: "likely" };
        const boxes = mod.buildCell({ ...image, suggestion: guess }, 0, classes, false);
        const plain = mod.buildCell({ id: "i3", name: "c.jpg", suggestion: guess }, 1, classes, false);
        const chip = boxes.querySelector(".thumb-marks");
        const before = chip.querySelector(".thumb-marks-guesses").textContent;
        boxes.dataset.guesses = "3";  // as the outlines leave it
        mod.paintClass(boxes, { ...image, suggestion: guess }, classes, false);
        return {
          boxes: [chip.className, Boolean(chip.querySelector(".suggest-icon")), chip.querySelector(".thumb-marks-boxes").textContent,
                  Boolean(boxes.querySelector(".thumb-suggest")), before],
          again: boxes.querySelector(".thumb-marks-guesses").textContent,
          plain: [Boolean(plain.querySelector(".thumb-marks")), Boolean(plain.querySelector(".thumb-suggest"))],
        };
        """,
    )
    # the count of the suggestions is written by the outlines when they are read, and kept when the chip is redrawn
    assert shown["boxes"] == ["thumb-marks is-suggested is-likely", True, "2", False, ""]
    assert shown["again"] == "3"
    assert shown["plain"] == [False, True]
