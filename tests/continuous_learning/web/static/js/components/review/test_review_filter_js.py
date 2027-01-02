# ruff: noqa: E501 (lines of JavaScript)
import json
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "review", "review-filter.js")

SETUP = """
Object.defineProperty(Element.prototype, "options", { get() { return this.querySelectorAll("option"); } });
const make = (options = {}) => {
  const calls = [];
  const filter = mod.createReviewFilter({ onChange: (state) => calls.push(state), ...options });
  document.body.append(filter.element);
  const segment = (id) => filter.element.querySelector(`[data-segment="${id}"]`);
  return { filter, calls, segment };
};
"""


@needs_node
def test_the_toolbar_has_two_rows_with_the_order_and_the_held_toggle_in_the_first():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { filter } = make({ ordering: true, onEverything() {} });
        const within = (row, cls) => filter.element.querySelector(`.review-row-${row}`).querySelector(cls) !== null;
        return [
          ["segments", "review-order", "review-include"].map((cls) => within("upper", `.${cls === "segments" ? "review-segments" : cls}`)),
          ["review-levels", "review-statuses"].map((cls) => within("lower", `.${cls}`)),
          // All images is the fourth segment of the one group, never a button of its own at the end
          filter.element.querySelector(".review-segments > .review-everything[role=radio]") !== null,
          // Label: the end (the buttons the screen adds) closes the row of the levels
          ((label) => ["upper", "lower"].map((row) => label.element.querySelector(`.review-row-${row} .review-end`) !== null))(
            make({ ordering: true, onEverything() {}, endInLevels: true }).filter),
        ];
        """,
    )
    assert shown == [[True, True, True], [True, True], True, [False, True]]


@needs_node
def test_the_segment_that_is_off_stays_focusable_says_why_and_does_not_change_the_filter():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { filter, calls, segment } = make({ onLearn() {} });
        filter.setModel(false);
        const off = segment("review");
        const note = filter.element.querySelector(".review-learn-first");
        const state = () => [off.getAttribute("aria-disabled"), off.getAttribute("tabindex"), off.getAttribute("aria-describedby"), note.hidden];
        const without = state();
        off.click();
        const clicked = calls.length;
        filter.setModel(true);
        return { without, clicked, withModel: [segment("review").getAttribute("aria-disabled"), note.hidden] };
        """,
    )
    assert shown["without"] == ["true", "0", "review-learn-first", False]
    assert shown["clicked"] == 0
    assert shown["withModel"] == [None, True]


@needs_node
def test_suggestions_to_review_asked_before_any_suggestion_show_no_levels_no_order_and_no_second_note():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { filter } = make({ ordering: true, onLearn() {} });
        filter.setModel(false);
        filter.set({ segment: "review", level: null, includeReference: false });
        const find = (cls) => filter.element.querySelector(cls);
        const off = [find(".review-levels").hidden, find(".review-order").hidden, find(".review-learn-first").hidden];
        filter.setModel(true);
        return { off, on: [find(".review-levels").hidden, find(".review-order").hidden] };
        """,
    )
    assert shown == {"off": [True, True, True], "on": [False, False]}


@needs_node
def test_while_a_learning_runs_the_note_before_any_suggestion_says_they_come_when_it_ends_with_no_link():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { filter } = make({ onLearn() {} });
        filter.setModel(false);
        const note = () => filter.element.querySelector(".review-learn-first");
        const said = () => [note().firstChild.textContent, note().querySelector("button").hidden];
        filter.setLearning(true);
        const running = said();
        filter.setPaused(true);
        const both = said();
        filter.setLearning(false);
        const paused = said();
        filter.setPaused(false);
        return [running, both, paused, said()];
        """,
    )
    assert shown == [
        ["ui.review.learn_running", True],
        ["ui.review.learn_running", True],
        ["ui.review.learn_paused", False],
        ["ui.review.learn_first", False],
    ]
    for language in ("en", "pt"):
        assert texts(language)["ui.review.learn_running"] and texts(language)["ui.review.learn_paused"]


@needs_node
def test_suggestions_without_a_version_turn_the_review_segment_on_and_the_arrows_skip_it_when_off():
    """Suggestions of a deleted version still count as suggestions to review."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { filter, calls, segment } = make();
        filter.setModel(false);
        const row = filter.element.querySelector(".review-segments");
        const press = (name) => row.dispatchEvent({ type: "keydown", key: name, preventDefault() {}, stopPropagation() {} });
        press("ArrowRight");
        const skipped = filter.state().segment;
        filter.setCounts({ to_review: 0, held_back: 3 });
        const held = segment("review").getAttribute("aria-disabled");
        filter.setCounts({ to_review: 2, held_back: 0 });
        const listed = segment("review").getAttribute("aria-disabled");
        filter.setCounts({ to_review: 0, held_back: 0 });
        return [skipped, held, listed, segment("review").getAttribute("aria-disabled")];
        """,
    )
    assert shown == ["labeled", None, None, "true"]
    assert "Learn" not in texts("pt")["ui.review.empty.go_learn"]


@needs_node
def test_show_everything_and_the_segment_pressed_again_show_every_image():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const asked = [];
        const { filter, calls, segment } = make({ onEverything: () => asked.push("everything") });
        segment("to_label").click();
        const pressedAgain = [asked.length, calls.length];
        segment("labeled").click();
        const other = [asked.length, calls.length, filter.state().segment];
        filter.element.querySelector(".review-everything").click();
        const button = [asked.length, calls.length];
        const without = make();
        without.segment("to_label").click();
        return { pressedAgain, other, button, without: [without.calls.length, without.filter.element.querySelector(".review-everything")] };
        """,
    )
    assert shown["pressedAgain"] == [1, 0] and shown["other"] == [1, 1, "labeled"]
    assert shown["button"] == [2, 1] and shown["without"] == [1, None]


@needs_node
def test_show_everything_is_pressed_only_while_the_list_is_every_image():
    pressed = dom_run(
        MODULE,
        SETUP
        + """
        let other = false;
        const { filter } = make({ onEverything() {}, listsEverything: () => !other });
        filter.set({ segment: null });
        const all = () => filter.element.querySelector(".review-everything");
        const everything = all().getAttribute("aria-checked");
        other = true;
        filter.set({ segment: null });
        return [everything, all().getAttribute("aria-checked"), all().textContent, all().title];
        """,
    )
    # its name and its tooltip say what it lists
    assert pressed == ["true", "false", "ui.review.everything", "ui.review.everything_help"]


@needs_node
def test_the_labeled_tab_of_an_image_type_does_not_speak_of_boxes():
    # classification and anomaly have no boxes, so the tooltip of Labeled has its own words
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const title = (boxes) => make({ boxes, words: (key) => key }).segment("labeled").getAttribute("title");
        return [title(true), title(false)];
        """,
    )
    assert shown == ["ui.review.segment_hint.labeled", "ui.review.segment_hint.labeled_image"]
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        hint = texts["ui.review.segment_hint.labeled_image"]
        assert "box" not in hint.lower() and "caixa" not in hint.lower() and "shape" not in hint.lower()


def test_the_order_menu_and_the_reasons_are_words_never_numbers():
    for language in ("en", "pt"):
        words = texts(language)
        for key in ("unsure", "looks_new", "variety"):
            assert not re.search(r"[0-9%]", words[f"ui.review.reason.{key}"])
        for key in ("help_to_label", "help_review", "help_useful"):
            assert not re.search(r"[0-9%]", words[f"ui.review.order.{key}"])
        assert "ui.review.order.help" not in words and words["ui.review.order.info"]


@needs_node
def test_suggestions_to_review_say_why_no_box_is_likely_and_how_the_level_is_set():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { filter } = make({ boxes: true });
        filter.setCounts({ to_review: 3, likely: 0, uncertain: 3 }, 2);
        filter.set({ segment: "review" });
        const note = () => filter.element.querySelector(".review-likely-note");
        const read = () => [note().hidden, note().textContent];
        filter.setLikely({ status: "too_few_examples", more_images: null, images_left: 40 });
        const few = read();
        filter.set({ segment: "to_label" });
        const elsewhere = note().hidden;
        filter.set({ segment: "review" });
        filter.setLikely({ status: "calibrated" });
        return { few, elsewhere, calibrated: note().hidden };
        """,
    )
    assert shown["few"] == [False, "ui.boxreview.likely.too_few ui.review.likely_rule"]
    assert shown["elsewhere"] is True and shown["calibrated"] is True


@needs_node
def test_labeled_of_a_type_of_objects_offers_complete_and_no_object_as_toggles_and_no_note():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { filter, segment } = make({ boxes: true });
        filter.setCounts({ to_label: 3, to_review: 0, labeled: 5, status: { in_progress: 3, complete: 4, no_object: 1 } });
        segment("labeled").click();
        const chips = () => [...filter.element.querySelectorAll(".chip-status")];
        const listed = [chips().map((chip) => chip.dataset.status), chips()[0].querySelector(".review-count").textContent, filter.element.querySelector(".review-status-note")];
        chips()[0].click();
        const chosen = filter.state().status;
        chips()[0].click();  // pressed again: every state
        return [...listed, chosen, filter.state().status];
        """,
    )
    # an image in progress is to label, not labeled; no "All" chip beside the segment All images
    assert shown == [["complete", "no_object"], "4", None, "complete", None]


@needs_node
def test_accept_all_likely_shows_under_suggestions_to_review_names_its_reach_and_is_gone_without_a_likely_one():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let opened = 0;
        const { filter } = make({ onBatch: () => { opened += 1; }, scope: () => ({ task: 2, job: null }) });
        const batch = () => filter.element.querySelector(".review-batch");
        filter.setCounts({ to_review: 3, likely: 2 });
        const labeling = batch().hidden;
        filter.set({ segment: "review" });
        const on = [batch().hidden, batch().textContent, batch().title];
        batch().click();
        filter.setCounts({ to_review: 1, likely: 0 });
        return [labeling, on, batch().hidden, opened, make().filter.element.querySelector(".review-batch")];
        """,
    )
    assert shown == [
        True,
        [False, "ui.likelybatch.button.task", "ui.boxbatch.class.hint"],
        True,
        1,
        None,
    ]


@needs_node
def test_the_open_count_is_the_number_of_the_open_tab_and_none_while_a_chip_narrows_it():
    """The heading of the image list counts as the tab that is open."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { filter, segment } = make({ boxes: true });
        const before = filter.openCount();
        filter.setCounts({ to_label: 39, to_review: 0, labeled: 1, status: { in_progress: 0, complete: 1, no_object: 0 } });
        const toLabel = filter.openCount();
        segment("labeled").click();
        const labeled = filter.openCount();
        filter.element.querySelector('.chip-status[data-status="complete"]').click();
        return [before, toLabel, labeled, filter.openCount()];
        """,
    )
    assert shown == [None, 39, 1, None]


@needs_node
def test_every_level_chip_of_boxes_has_its_own_icon_never_colour_alone():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { filter } = make({ boxes: true });
        filter.setCounts({ to_review: 3, likely: 1, uncertain: 1, dont_know: 1, check: 1 }, 2);
        filter.set({ segment: "review" });
        return [...filter.element.querySelectorAll(".chip-level .suggest-icon svg path")].map((path) => path.getAttribute("d"));
        """,
    )
    assert len(shown) == 4 and len(set(shown)) == 4  # Likely, Uncertain, Don't know, No object?


@needs_node
def test_a_level_chip_pressed_again_shows_every_level_and_the_arrows_reach_all_images():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const asked = [];
        const { filter } = make({ onEverything: () => asked.push("all") });
        filter.setCounts({ to_review: 3, likely: 1, uncertain: 2, dont_know: 0 }, 2);
        filter.set({ segment: "review" });
        const chip = () => filter.element.querySelector('.chip-level[data-level="uncertain"]');
        const levels = [...filter.element.querySelectorAll(".chip-level")].map((item) => item.dataset.level);
        chip().click();
        const chosen = [filter.state().level, chip().getAttribute("aria-pressed")];
        chip().click();
        const row = filter.element.querySelector(".review-segments");
        filter.set({ segment: "labeled" });
        row.dispatchEvent({ type: "keydown", key: "ArrowRight", preventDefault() {}, stopPropagation() {} });
        return { levels, chosen, again: filter.state().level, asked };
        """,
    )
    # no "All" chip beside the segment All images
    assert shown["levels"] == ["likely", "uncertain", "dont_know"]
    assert shown["chosen"] == ["uncertain", "true"] and shown["again"] is None
    assert shown["asked"] == ["all"]
