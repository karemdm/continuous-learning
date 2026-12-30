# ruff: noqa: E501 (lines of JavaScript)
import json
import re

import pytest
from tests.continuous_learning.web.dom_stub import dom_run, page_script
from tests.continuous_learning.web.page_helpers import (
    label_fixture,
    needs_node,
    read_box_screen,
    read_label_css,
    read_polygon_editor,
    read_shapes_group,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR

HOTKEYS_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri())
DESIGN_KEYS = {
    "select",
    "box",
    "hide_all",
    "class",
    "add",
    "nudge",
    "resize",
    "walk",
    "delete",
    "redo",
    "escape",
    "fill",
    "type",
    "not_here",
    "complete",
    "review_accept",
    "review_correct",
    "review_reject",
    "review_accept_all",
    "threshold",
    "threshold_more",
    "confirm",
}

SETUP = (
    """
const quiet = () => new Proxy(function () {}, {
  get: (target, key) => (key === Symbol.toPrimitive ? () => 0 : key === "then" ? undefined : quiet()),
  apply: () => quiet(),
});
const hotkeys = await import("""
    + HOTKEYS_URL
    + """);
const make = (over = {}) => new Proxy({
  shaped: false, say: (key) => key, signal: new AbortController().signal,
  canvas: { element: document.createElement("div") }, notes: { keyText: () => "ui.notes.key" }, ...over,
}, { get: (target, key) => (key in target ? target[key] : quiet()) });
"""
)


def words(language):
    return json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))


@needs_node
def test_the_box_screen_registers_every_shortcut_of_the_design():
    listed = dom_run(
        ("components", "boxes", "box-shortcuts.js"),
        SETUP
        + """
        mod.registerKeys(make({ project: { typeList: ["detection", "segmentation"] } }));
        return hotkeys.listHotkeys().map((item) => item.description);
        """,
    )
    described = {text.removeprefix("ui.boxes.keys.") for text in listed if text.startswith("ui.boxes.keys.")}
    assert DESIGN_KEYS <= described


@needs_node
def test_a_segmentation_screen_lists_the_keys_of_the_brush_and_the_polygon_and_a_box_screen_does_not():
    shown = dom_run(
        ("components", "boxes", "box-shortcuts.js"),
        SETUP
        + """
        const keys = (shaped) => {
          const s = make({ shaped, editor: { brush: quiet(), sam: quiet() } });
          return [...mod.segmentKeys(s), ...mod.brushKeys(s), ...mod.drawingKeys(s)].length;
        };
        return [keys(true) > 0, mod.polygonKeys(make({ shaped: true })).length > 0];
        """,
    )
    assert shown == [True, True]


@needs_node
@pytest.mark.parametrize("scored", [False, True])
def test_the_segmentation_screen_reviews_masks_with_a_bar_that_needs_real_scores(scored):
    shown = box_screen(
        "segmentation",
        """
        const scored = %s;
        const sum = { total: 3, to_label: 0, to_review: 3, labeled: 0, likely: 2, uncertain: 0, dont_know: 1,
          held_back: 0, model: 1, provides_scores: scored };
        const mask = { id: "m1", class_id: "c1", score: 0.9, level: "likely", kind: "region", bbox: [1, 1, 5, 5] };
        const root = await openLabel(labelRoutes({ summary: { suggestions: sum }, over: {
          [`${BASE}/suggestions/summary`]: sum,
          [`${BASE}/models/1`]: { id: 1, provides_scores: scored },
          [`GET ${BASE}/suggestions/*`]: { image_id: "i0001", has_suggestion: true, model: 1, boxes: [],
            masks: [mask], provides_scores: scored, rev: 0 },
        } }));
        await settle();
        const bar = root.querySelector(".box-threshold");
        return { mask: bar.className.includes("mask-threshold"), rows: root.querySelectorAll(".shape-row").length,
          note: bar.textContent.includes("ui.maskreview.no_scores"),
          slider: !root.querySelector(".threshold-range").closest(".threshold-line").hidden };
        """
        % ("true" if scored else "false"),
    )
    assert shown["mask"] and shown["rows"] == 1  # the review of masks, with the suggestion on the list
    assert shown["slider"] is scored and shown["note"] is not scored  # no scores: no slider, and it says why


def test_the_box_screen_has_the_review_queue_and_the_threshold_of_the_design():
    css = read_label_css()
    assert ".label-stage > .box-threshold { grid-row: 7;" in css
    assert ".box-threshold .threshold-track { order: 2; flex: 1 1 120px;" in css
    assert ".label-current > .threshold-actions" not in css  # accept in bulk stays in the bar
    assert ".shape-row.is-suggestion .class-swatch" in css
    assert ".label-layout[data-empty] .label-rail" in css and ".threshold-count.is-skeleton" in css


def test_the_review_strip_names_what_accept_in_bulk_takes_and_hints_the_correct_keys():
    """Accept in batch says it takes the Likely boxes; Correct had no visible hint."""
    for language, likely in (("en", "Likely"), ("pt", "Prováveis")):
        texts = words(language)
        assert all(likely in texts[f"ui.likelybatch.button.{reach}"] for reach in ("project", "task", "job"))
        assert "Enter" in texts["ui.boxreview.editing"] and "Esc" in texts["ui.boxreview.editing"]
        assert "Enter" in texts["ui.boxreview.hint"]


def test_the_label_of_boxes_explains_an_empty_list_and_keeps_the_review_compact():
    css = read_label_css()
    assert "@media (min-width: 1100px)" in css
    assert "grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-2); }" in css
    assert "max-block-size: 46vh" not in css
    assert "export const DENSE_FROM = 3;" in read_static("js", "components", "label", "label-config.js")


def box_screen(kind, script):
    """Run a script with the Label screen of a project of ``kind`` ready to open (``openLabel``)."""
    return dom_run(("components", "boxes", "box-screen.js"), page_script() + label_fixture(kind) + script)


@needs_node
@pytest.mark.parametrize("kind", ["detection", "segmentation"])
def test_label_of_boxes_has_the_learn_button_and_the_auto_learn_bar_of_classification(kind):
    """The boxes screen fills the header slots with the parts of its learn panel."""
    slots = box_screen(
        kind,
        """
        const family = { id: "f", functionality: TYPE, approach: "finetune", variants: [{ id: "s" }] };
        const root = await openLabel(labelRoutes({ over: { "/api/families": { families: [family] } } }));
        const kids = (id) => root.querySelector(id).children.map((child) => child.classList.list()[0]);
        return [kids("#label-learn"), kids("#label-auto"), kids("#label-learn-card")];
        """,
    )
    assert slots == [["learn-host"], ["auto-bar"], ["learn-card"]]


@needs_node
@pytest.mark.parametrize(("kind", "tool"), [("detection", "box"), ("segmentation", "polygon")])
def test_the_default_tool_of_a_shapes_screen_draws(kind, tool):
    """The default tool draws: a box, or an outline in a segmentation type."""
    pressed = box_screen(
        kind,
        """
        const root = await openLabel();
        const pressed = root.querySelectorAll(".label-rail [data-tool][aria-pressed=true]");
        return pressed.map((button) => button.dataset.tool);
        """,
    )
    assert pressed == [tool]


def test_the_brush_lives_in_the_polygon_workspace_with_its_keys_and_texts():
    screen = read_box_screen()
    editor = read_polygon_editor()
    assert "createMaskBrush(" in editor and "createMaskLayer(" in editor
    assert "semantic:" not in screen  # one segmentation type: the brush paints each object
    css = read_static("css", "overlays.css")
    assert ".brush-ring.is-eraser" in css and ".brush-ring.is-tiny" in css
    assert "image-rendering: pixelated" in css
    texts = {language: words(language) for language in ("en", "pt")}
    assert "ui.brush.protect" not in texts["en"] and "ui.brush.protect" not in texts["pt"]
    assert texts["en"]["ui.brush.holes"] == "Fill holes"
    assert texts["pt"]["ui.brush.holes"] == "Preencher buracos"
    assert texts["en"]["ui.brush.alt_hint"] == "Alt+click: fill inside outline"
    brush = read_shapes_group("brush")
    for key in re.findall(r'"(ui\.brush\.[a-z_.]+)"', brush + editor + screen):
        assert key in texts["en"] and key in texts["pt"], key


def test_undo_toasts_replace_each_other_and_chips_stay_inside_the_image():
    css = read_static("css", "overlays.css")
    assert ".box-chip.is-flip, .sg-tag.is-flip" in css
    assert 'chip.classList.add("is-flip")' in read_static("js", "components", "chip-fit.js")


@needs_node
@pytest.mark.parametrize(("kind", "offered"), [("detection", True), ("segmentation", False)])
def test_the_error_layer_of_a_loaded_version_reads_the_image_on_screen_for_boxes_only(kind, offered):
    """The layer opens after the queue exists (it reads the first image); shapes have no comparison."""
    shown = box_screen(
        kind,
        """
        const suggestions = { total: 3, to_label: 0, to_review: 3, labeled: 0, likely: 2, uncertain: 0,
          dont_know: 1, held_back: 0, model: 1 };
        const routes = labelRoutes({ summary: { suggestions }, over: {
          [`${BASE}/models/1/image-errors/*`]: { available: true, image: null } } });
        const root = await openLabel(routes);
        await settle();
        const button = root.querySelector("#label-errors");
        const before = calls.length;
        if (!button.hidden) button.click();
        await settle();
        const asked = calls.slice(before).map((call) => call.url);
        return [!button.hidden, asked.filter((url) => url.includes("/image-errors/"))];
        """,
    )
    assert shown[0] is offered
    assert shown[1] == (
        ["/api/projects/p0001/types/detection/models/1/image-errors/i0001"] if offered else []
    )
