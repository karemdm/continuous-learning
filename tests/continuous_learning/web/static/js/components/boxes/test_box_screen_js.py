import json
import re

from tests.continuous_learning.web.page_helpers import (
    read_box_screen,
    read_component,
    read_label_css,
    read_label_screen,
    read_polygon_editor,
    read_shapes_group,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR


def test_the_box_screen_registers_every_shortcut_of_the_design():
    screen = read_box_screen()
    described = set(re.findall(r'(?:t|say)\("ui\.boxes\.keys\.([a-z_]+)"\)', screen))
    assert described == {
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
    catalog = read_static("js", "shell", "key-catalog.js")
    for code in ("KeyV", "KeyB", "KeyO", "KeyT", "KeyN", "Delete", "KeyZ"):
        assert f'"{code}"' in catalog, code
    assert '"Escape"' in screen
    # held keys: Space pans and H hides the boxes while they are down
    assert 'event.code === "Space"' in screen and 'keyIs("box.hide", event)' in screen
    assert "registerScopedHotkeys(" in screen


def test_the_segmentation_screen_reviews_masks_with_a_bar_that_needs_real_scores():
    screen = read_box_screen()
    assert "shaped ? createMaskReview : createBoxReview" in screen
    assert "shaped ? createMaskThreshold : createBoxThreshold" in screen
    review = read_shapes_group("review")
    assert "provides_scores === true" in review and "/suggestions/${id}/review" in review
    assert '"correct"' in review and "accepted_all" in review and "batch: true" in review
    bar = read_static("js", "components", "shapes", "mask-threshold.js")
    assert "s.line.hidden = !s.scored" in bar and "ui.maskreview.no_scores" in bar and 'type: "range"' in bar


def test_the_box_screen_has_the_review_queue_and_the_threshold_of_the_design():
    screen = read_box_screen()
    assert 'kind: "unlabeled"' not in screen and "createBoxThreshold" in screen
    assert '(counts.to_review > 0 ? "review" : "labeled") : "to_label"' in screen
    bar = read_static("js", "components", "box-threshold.js")
    assert 'type: "range"' in bar and "aria-valuetext" in bar and "ui.boxreview.accept_all.ask" in bar
    review = read_component("box-review.js")
    assert "...(batch ? { batch: true } : {})" in review and "function setThreshold(s, value)" in review
    css = read_label_css()
    assert ".label-stage > .box-threshold { grid-row: 7;" in css


def test_a_box_drawn_while_suggestions_wait_never_moves_the_labeled_count():
    """Issue #646: the header went from 5 to 6 of 12 labeled although the suggestion was still pending."""
    screen = read_box_screen()
    recount = screen[screen.index("export function recount(s, before, after) {") :]
    recount = recount[: recount.index("\n}\n")]
    assert "const waiting = s.review.tally().total > 0;" in recount
    assert "const delta = waiting ? 0 :" in recount


def test_the_shapes_tab_lists_the_suggestions_with_select_hide_and_reject():
    # issue #627: the Shapes tab listed only the boxes of the person, not the suggestions on the image
    screen = read_box_screen()
    assert "s.review.list(), s.review.selected()?.id ?? null)" in screen
    assert "s.review?.setHidden(guesses, isolated)" in screen and "rejectSuggestion(s, id)" in screen
    shapes = read_static("js", "components", "shape-list.js")
    assert "onDelete(box.id, true)" in shapes and "toggleEye(s, box, event.shiftKey, guess)" in shapes
    assert "onSelect(box.id, guess)" in shapes and "const split = splitKeys(s.hidden);" in shapes
    review = read_component("box-review.js")
    assert "return shown(s, item) && !s.hiddenIds.has(item.id);" in review
    css = read_label_css()
    assert ".shape-row.is-suggestion .class-swatch" in css


def test_boxes_have_explicit_negatives_complete_and_not_here():
    screen = read_box_screen()
    # Ctrl+Enter marks complete, N marks the current class not here, "Nothing to find here" is one click
    # that can be undone
    assert 'event.code === "Enter" || event.code === "NumpadEnter", mod: true' in screen
    assert "toggleAbsent(s, s.currentId)" in screen and "toggleComplete(s, true)" in screen
    assert "onAction: () => undoOn(s, imageId)" in screen  # Undo, also after the next image opened
    # the shortcut and the button share one path: both give the notice and Undo
    assert (
        "handler: () => toggleComplete(s, true) }" in screen
        and "onComplete: () => toggleComplete(s, true)" in screen
    )
    assert "if (empty || wasHeld) {" in screen
    assert "helpKey: `box_help_${project.id}`" in screen  # the line of help shows once per project
    # a box drawn for a class removes its "not here" mark, so the save is never refused
    assert "state.absent.filter((classId) => !boxes.some((box) => box.class_id === classId))" in screen
    shapes = read_static("js", "components", "shape-list.js")
    assert "ui.boxes.footer.complete" in shapes and "ui.boxes.absent.chip" in shapes
    queue = read_static("js", "components", "label-queue.js")
    assert "stateIcon(marked)" in queue  # the thumbnail of a labelled image has the icon of its state


def test_the_more_actions_button_off_with_no_shape_says_why_in_its_tooltip():
    """The More actions button of the bottom bar is off with no box or shape: its tooltip says why (#1288)."""
    box = read_box_screen()
    assert "moreButton.disabled = count === 0;" in box
    assert 'moreButton.title = s.say(count === 0 ? "ui.boxes.more_empty" : "ui.boxes.more");' in box
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert texts["ui.boxes.more_empty"].startswith(texts["ui.boxes.more"])
        assert texts["ui.shapes.more_empty"].startswith(texts["ui.boxes.more"])
    assert (
        "box"
        in json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))[
            "ui.boxes.more_empty"
        ]
    )


def test_undo_goes_back_to_the_image_marked_complete_when_the_next_one_has_nothing_to_undo():
    """After Ctrl+Enter the next image has an empty history: Ctrl+Z and Undo used to do nothing (#886)."""
    screen = read_box_screen()
    assert "s.markedId = s.queue.current().id;" in screen and "function undoTarget(s)" in screen
    assert 's.q("#label-undo").disabled = !image || undoTarget(s) === null;' in screen
    travel = screen[screen.index("export function travel(s, back)") :]
    assert "undoOn(s, target);" in travel[: travel.index("\n}\n")]


def test_box_screen_e_key_corrects_in_review_and_toggles_errors_only_outside_it():
    """E corrects a suggestion in review; only outside review does it toggle the error layer."""
    screen = read_box_screen()
    # in a segmentation type E is the eraser (issue #226): the error layer keeps it in the types of boxes
    key_e = 'keyIs("box.errors", event) && !s.shaped && !event.repeat && !s.review.active()'
    assert key_e + " && !s.errorLayer.button.hidden" in screen


def test_the_label_of_boxes_explains_an_empty_list_and_keeps_the_review_compact():
    screen = read_box_screen()
    assert "showListEmpty(s)" in screen and "ui.boxes.empty.held.action" in screen
    assert 'holder.dataset.review = "yes"' in screen  # the held notice shares the strip of the image
    threshold = read_static("js", "components", "box-threshold.js")
    assert "dock: () => dock(s)" in threshold and "is-skeleton" in threshold
    assert "export const DENSE_FROM = 3;" in read_static("js", "components", "label", "label-config.js")
    css = read_label_css()
    assert ".label-layout[data-empty] .label-rail" in css
    assert "@media (min-width: 1100px)" in css and ".threshold-count.is-skeleton" in css
    assert "grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-2); }" in css
    assert "max-block-size: 46vh" not in css


def test_label_of_boxes_has_the_learn_button_and_the_auto_learn_bar_of_classification():
    """The boxes screen fills the header slots and its empty state focuses the button (#937)."""
    boxes = read_box_screen()
    assert 's.q("#label-learn").append(s.learn.button)' in boxes
    assert 's.q("#label-auto").append(s.learn.autoBar)' in boxes
    assert 's.q("#label-learn-card").append(s.learn.card)' in boxes
    assert "toTrain: isObjectType(s.project.type)" in boxes  # objects learn in Models > Train, as in Data
    assert 's.learn.button.querySelector("button")?.focus()' in boxes
    assert 'document.querySelector("#label-learn button")' not in boxes
    assert "s.learn.refreshTexts();" in boxes and "s.learn.refresh();" in boxes


def test_the_first_drag_on_a_box_image_draws_and_the_how_to_shows_with_no_box_yet():
    """The default tool draws; the strip of an image with no box carries the one-time hint (#608)."""
    box = read_box_screen()
    assert (
        'const DEFAULT_TOOL = "box"' in box and 'const firstTool = shaped ? "polygon" : DEFAULT_TOOL;' in box
    )
    assert "setTool(s, s.firstTool)" in box
    assert "pressed: tool.id === s.firstTool" in box and "toolBeforeDraw: firstTool" in box
    assert "firstBoxHint(s, current, true)" in box and "firstBoxHint(s, current)" in box


def test_the_error_layer_opens_after_the_queue_exists():
    screen = read_box_screen()
    assert screen.index("s.queue = createLabelQueue(") < screen.index(
        "s.errorLayer.setModel(s.loadedModel);  // after"
    )


def test_the_box_screen_remembers_its_segment_and_shows_loading_not_empty():
    screen = read_box_screen()
    assert "export function startSegment(saved, counts)" in screen
    assert "writeSetting(s.segmentKey, state.segment)" in screen
    assert "startSegment(readSetting(s.segmentKey), s.counts)" in screen
    assert 't(loading ? "ui.loading" : "ui.label.queue.empty")' in screen
    assert "dataset.loading = String(s.firstLoad && index < 0)" in screen
    assert '.label-work[data-loading="true"] .label-canvas' in read_label_css()


def test_undo_toasts_replace_each_other_and_chips_stay_inside_the_image():
    screen = read_box_screen()
    assert screen.count("group: UNDO_GROUP") == 3
    fit = read_static("js", "components", "chip-fit.js")
    assert 'chip.classList.add("is-flip")' in fit
    assert 'keepChipsInside(s.surface, ".box-chip")' in read_component("box-editor.js")
    assert 'keepChipsInside(s.surface, ".sg-tag")' in read_component("box-review.js")
    assert ".box-chip.is-flip, .sg-tag.is-flip" in read_static("css", "overlays.css")


def test_the_review_strip_names_what_accept_in_bulk_takes_and_hints_the_correct_keys():
    """Issue #629: the button said "all" but takes the Likely boxes; Correct had no visible hint."""
    for language, likely in (("en", "Likely"), ("pt", "Prováveis")):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert likely in words["ui.boxreview.accept_all"]
        assert "Enter" in words["ui.boxreview.editing"] and "Esc" in words["ui.boxreview.editing"]
        assert "Enter" in words["ui.boxreview.hint"]
    screen = read_box_screen()
    assert '"muted current-how current-editing"' in screen
    css = read_label_css()
    assert ".label-current:has(.current-editing) > .threshold-actions { display: none; }" in css


def test_the_bulk_accept_buttons_stay_in_the_strip_whatever_is_selected():
    """Issue #629: they moved between the strip and the bar with the selection, so the image jumped."""
    screen = read_box_screen()
    assert "  if (s.wide.matches) {" in screen and "holder.append(s.threshold.actions);" in screen
    assert 's.wide.matches && holder.dataset.review === "yes"' not in screen
    css = read_label_css()
    assert ".box-threshold .threshold-range { order: 2; flex: 1 1 120px;" in css


def test_the_counters_follow_an_edit_and_say_what_they_count():
    # issue #630: the tabs and the class counters lagged a second behind the edit
    screen = read_box_screen()
    recount = screen[screen.index("export function recount(s, before, after) {") :]
    recount = recount[: recount.index("\n}\n")]
    assert "s.picker.setCounts(s.summary.per_class)" in recount
    assert "s.reviewFilter.setCounts(s.counts, s.loadedModel)" in recount
    assert "title = words(hint)" in read_static("js", "components", "label-progress.js")
    assert "title: s.words(s.hint)" in read_static("js", "components", "class-picker.js")


def test_the_brush_lives_in_the_polygon_workspace_with_its_keys_and_texts():
    screen = read_box_screen()
    assert "...(s.shaped ? [...segmentKeys(s), ...brushKeys(s), ...drawingKeys(s)] : [])" in screen
    assert 'pageKey("box.brush")' in screen and "brush.penToggle()" in screen and "brush.penMove(" in screen
    assert 'keyIs("box.errors", event) && !s.shaped' in screen  # E is the eraser there, not the error layer
    assert "semantic:" not in screen  # one segmentation type: the brush paints each object
    assert "maskPng: (imageId, item, before) => s.editor.maskPng(" in screen
    editor = read_polygon_editor()
    assert "createMaskBrush(" in editor and "createMaskLayer(" in editor
    brush = read_shapes_group("brush")
    assert "ringOffset(" in brush
    assert 'showToast(t("ui.brush.phone_hint"), { timeout: UNDO_TOAST_MS, group: DRAW_HINT })' in screen
    css = read_static("css", "overlays.css")
    assert ".brush-ring.is-eraser" in css and ".brush-ring.is-tiny" in css
    assert "image-rendering: pixelated" in css
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert "ui.brush.protect" not in texts["en"] and "ui.brush.protect" not in texts["pt"]
    assert texts["en"]["ui.brush.holes"] == "Fill holes"
    assert texts["pt"]["ui.brush.holes"] == "Preencher buracos"
    assert texts["en"]["ui.brush.alt_hint"] == "Alt+click: fill inside outline"
    for key in re.findall(r'"(ui\.brush\.[a-z_.]+)"', brush + editor + screen):
        assert key in texts["en"] and key in texts["pt"], key


def test_answering_the_last_suggestion_keeps_the_image_open_until_it_is_marked_complete():
    screen = read_box_screen()
    assert 'q("#label-advance")' in screen
    assert 'q(s, "#label-advance")' in read_label_screen()
    said = screen[screen.index("export function sayAllAnswered") :]
    assert '"ui.boxreview.all_answered"' in said[: said.index("\n}\n")]
    for name in ("function rejectSuggestion", "function answerSuggestion", "function acceptAll"):
        body = screen[screen.index("export " + name) :]
        body = body[: body.index("\n}\n")]
        assert "sayAllAnswered(s)" in body and "s.queue.move(1)" not in body, name


def test_a_tool_picked_on_the_rail_gives_the_focus_to_the_image_so_enter_and_esc_act_on_it():
    screen = read_box_screen()
    sam = read_shapes_group("sam")
    editor = read_polygon_editor()
    layer = read_static("js", "components", "shapes", "mask-layer.js")
    assert "if (s.rail.element.contains(document.activeElement)) {" in screen
    assert "s.canvas.element.focus({ preventScroll: true });" in screen
    # a mouse click lets go of the option buttons (a key press keeps the focus): Enter accepts the candidate
    assert sam.count("letGo(event, ") == 5  # the function and its four buttons
    assert "if (event.detail > 0) {" in sam
    assert "const edge = dimmed ? EDGE_DIM : selected || hovered ? 1 : EDGE_ALPHA;" in editor
    assert "outlined(s, item.bits, item.color, thick)" in layer


def test_the_check_note_has_its_own_line_at_any_width():
    # issue #712: the note was a hint of the strip, so it was hidden below 900 px
    screen = read_box_screen()
    assert "paintCheckNote(" in screen and "box-check-note" not in screen
    assert "note.dataset.kind = CHECK_NOTE" in screen


def test_the_box_screen_repaints_every_text_when_the_language_changes():
    # issue #821: the queue chips, "Show everything" and the dismiss button kept the old language
    screen = read_box_screen()
    assert '"cl:language", () => paintLanguage(s)' in screen
    handler = screen[screen.index("export function paintLanguage(s) {") :]
    handler = handler[: handler.index("\n}\n")]
    assert (
        "s.reviewFilter.refresh();" in handler
        and "s.threshold.refresh();" in handler
        and "paintStrip(s);" in handler
    )
    assert "export function paintHelp(s)" in screen
