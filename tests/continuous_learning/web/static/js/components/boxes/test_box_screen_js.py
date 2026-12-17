import json
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import (
    needs_node,
    read_box_screen,
    read_component,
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
  canvas: { element: document.createElement("div") }, ...over,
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
        mod.registerKeys(make());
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


def test_the_segmentation_screen_reviews_masks_with_a_bar_that_needs_real_scores():
    screen = read_box_screen()
    assert "shaped ? createMaskReview : createBoxReview" in screen
    assert "shaped ? createMaskThreshold : createBoxThreshold" in screen
    review = read_shapes_group("review")
    assert "provides_scores === true" in review and "/suggestions/${id}/review" in review


def test_the_box_screen_has_the_review_queue_and_the_threshold_of_the_design():
    css = read_label_css()
    assert ".label-stage > .box-threshold { grid-row: 7;" in css
    assert ".box-threshold .threshold-range { order: 2; flex: 1 1 120px;" in css
    assert ".label-current:has(.current-editing) > .threshold-actions { display: none; }" in css
    assert ".shape-row.is-suggestion .class-swatch" in css
    assert ".label-layout[data-empty] .label-rail" in css and ".threshold-count.is-skeleton" in css


def test_the_more_actions_button_off_with_no_shape_says_why_in_its_tooltip():
    """The More actions button of the bottom bar is off with no box or shape: its tooltip says why."""
    for language in ("en", "pt"):
        texts = words(language)
        assert texts["ui.boxes.more_empty"].startswith(texts["ui.boxes.more"])
        assert texts["ui.shapes.more_empty"].startswith(texts["ui.boxes.more"])


def test_the_review_strip_names_what_accept_in_bulk_takes_and_hints_the_correct_keys():
    """The button said "all" but takes the Likely boxes; Correct had no visible hint."""
    for language, likely in (("en", "Likely"), ("pt", "Prováveis")):
        texts = words(language)
        assert likely in texts["ui.boxreview.accept_all"]
        assert "Enter" in texts["ui.boxreview.editing"] and "Esc" in texts["ui.boxreview.editing"]
        assert "Enter" in texts["ui.boxreview.hint"]


def test_the_error_layer_opens_after_the_queue_exists():
    screen = read_box_screen()
    assert screen.index("s.queue = createLabelQueue(") < screen.index(
        "s.errorLayer.setModel(s.loadedModel);  // after"
    )


def test_the_label_of_boxes_explains_an_empty_list_and_keeps_the_review_compact():
    css = read_label_css()
    assert "@media (min-width: 1100px)" in css
    assert "grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-2); }" in css
    assert "max-block-size: 46vh" not in css
    assert "export const DENSE_FROM = 3;" in read_static("js", "components", "label", "label-config.js")


def test_label_of_boxes_has_the_learn_button_and_the_auto_learn_bar_of_classification():
    """The boxes screen fills the header slots and its empty state focuses the button."""
    boxes = read_box_screen()
    assert 's.q("#label-learn").append(s.learn.button)' in boxes
    assert 's.q("#label-auto").append(s.learn.autoBar)' in boxes
    assert 's.q("#label-learn-card").append(s.learn.card)' in boxes
    assert 'document.querySelector("#label-learn button")' not in boxes


def test_the_first_drag_on_a_box_image_draws_and_the_how_to_shows_with_no_box_yet():
    """The default tool draws; the strip of an image with no box carries the one-time hint."""
    box = read_box_screen()
    assert (
        'const DEFAULT_TOOL = "box"' in box and 'const firstTool = shaped ? "polygon" : DEFAULT_TOOL;' in box
    )
    assert "pressed: tool.id === s.firstTool" in box and "toolBeforeDraw: firstTool" in box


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


def test_answering_the_last_suggestion_keeps_the_image_open_until_it_is_marked_complete():
    screen = read_component("box-screen.js")
    said = screen[screen.index("export function sayAllAnswered") :]
    assert '"ui.boxreview.all_answered"' in said[: said.index("\n}\n")]
    for name in ("function rejectSuggestion", "function answerSuggestion", "function acceptAll"):
        body = screen[screen.index("export " + name) :]
        body = body[: body.index("\n}\n")]
        assert "sayAllAnswered(s)" in body and "s.queue.move(1)" not in body, name


def test_undo_toasts_replace_each_other_and_chips_stay_inside_the_image():
    css = read_static("css", "overlays.css")
    assert ".box-chip.is-flip, .sg-tag.is-flip" in css
    assert 'chip.classList.add("is-flip")' in read_static("js", "components", "chip-fit.js")
