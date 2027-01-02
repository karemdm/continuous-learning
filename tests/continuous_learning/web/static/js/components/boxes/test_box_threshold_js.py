# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_box_screen, read_label_css

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "boxes", "box-threshold.js")

BAR = """
let complete = false;
const bar = mod.createBoxThreshold({ projectId: "p1", onChange() {}, onAcceptAll() {}, onBatch() {}, isComplete: () => complete });
document.body.append(bar.element);
const why = bar.element.querySelector(".threshold-why");
const batch = bar.element.querySelector(".threshold-batch");
bar.setSteps([0.9, 0.5]);
"""


@needs_node
def test_accept_in_batch_is_gone_without_a_likely_box_and_one_line_says_why_and_the_bar_has_no_level_toggles():
    shown = dom_run(
        MODULE,
        BAR
        + """
        bar.setTally({ shown: 2, total: 2, acceptable: 0 });
        const buttons = [...bar.element.querySelectorAll("button")].filter((b) => !b.closest(".threshold-ask") && b.className.includes("btn-secondary"));
        return { gone: batch.hidden, buttons: buttons.length,
          why: [why.hidden, why.textContent], muted: why.classList.contains("muted"), levels: [...bar.levels()] };
        """,
    )
    assert shown["gone"] is True and shown["muted"] is True
    # "Accept all Likely..." only: Mark complete accepts the Likely rest of the image
    assert shown["buttons"] == 1
    assert shown["why"] == [False, "ui.boxreview.accept_all.none"]
    assert shown["levels"] == ["likely", "uncertain"]  # the slider alone decides how many boxes are shown


@needs_node
def test_the_bar_explains_the_slider_and_what_mark_complete_does_behind_its_question_mark():
    shown = dom_run(
        MODULE,
        BAR
        + """
        bar.setTally({ shown: 2, total: 2, acceptable: 0 });
        const slider = bar.element.querySelector("input");
        const info = bar.element.querySelector(".threshold-info-button");
        const panel = bar.element.querySelector(".threshold-info-panel");
        const closed = panel.hidden;
        info.click();
        return [slider.title, slider.getAttribute("aria-label"), info.getAttribute("aria-label"), closed, panel.hidden,
          panel.querySelector(".threshold-complete").textContent];
        """,
    )
    assert shown == [
        "ui.boxreview.threshold.help",
        "ui.boxreview.threshold.label",
        "ui.review.threshold_info",
        True,
        False,
        "ui.boxreview.threshold.complete_hint",
    ]


@needs_node
def test_shift_a_asks_in_the_bar_and_close_gives_the_focus_back():
    shown = dom_run(
        MODULE,
        BAR
        + """
        const image = document.createElement("div");
        image.tabIndex = 0;
        document.body.append(image);
        image.focus();
        bar.setTally({ shown: 2, total: 3, acceptable: 0 });  // no Likely box: the shown ones are asked
        bar.askAcceptAll();
        const asking = [bar.asking(), bar.element.querySelector(".threshold-ask-text").textContent];
        const [, close] = bar.element.querySelectorAll(".threshold-ask button");
        close.click();
        return [asking, bar.asking(), document.activeElement === image];
        """,
    )
    assert shown == [[True, "ui.boxreview.accept_all.ask"], False, True]


@needs_node
def test_accept_in_batch_names_the_reach_of_the_scope_bar_and_stays_at_the_end_of_the_bar():
    shown = dom_run(
        MODULE,
        """
        let scope = null;
        const bar = mod.createBoxThreshold({ projectId: "p1", onChange() {}, onAcceptAll() {}, onBatch() {}, scope: () => scope });
        const batch = bar.element.querySelector(".threshold-batch");
        bar.setBatch(3);
        const names = [batch.textContent];
        for (const next of [{ task: 2, job: null }, { task: 2, job: 1 }]) {
          scope = next;
          bar.refresh();
          names.push(batch.textContent);
        }
        return [names, batch.hidden, bar.element.contains(batch), "actions" in bar, "dock" in bar];
        """,
    )
    assert shown == [
        ["ui.likelybatch.button.project", "ui.likelybatch.button.task", "ui.likelybatch.button.job"],
        False,
        True,
        False,
        False,
    ]


@needs_node
def test_the_hint_of_the_missing_images_is_an_estimate_and_says_when_the_project_has_too_few():
    shown = dom_run(
        MODULE,
        BAR
        + """
        const reason = bar.element.querySelector(".threshold-reason");
        bar.setBatch(0, { status: "too_few_examples", more_images: 50, images_left: 10 });
        const beyond = reason.textContent;
        bar.setBatch(0, { status: "too_few_examples", more_images: 5, images_left: 10 });
        const more = reason.textContent;
        bar.setBatch(0, { status: "from_text" });
        return [beyond, more, reason.textContent, why.textContent, why.classList.contains("is-reason")];
        """,
    )
    # one short line in the bar, the whole reason behind its "?"; boxes from a text are never Likely
    assert shown == [
        "ui.boxreview.likely.beyond",
        "ui.boxreview.likely.more",
        "ui.boxreview.likely.from_text",
        "ui.boxreview.likely.none",
        True,
    ]
    for language in ("pt", "en"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        assert "ui.boxreview.likely.beyond" in words
        assert "pelo menos" not in words["ui.boxreview.likely.more.other"]
        assert "at least" not in words["ui.boxreview.likely.more.other"]


@needs_node
def test_too_few_answers_whose_best_boxes_are_wrong_too_often_say_so_instead_of_asking_for_more_images():
    shown = dom_run(
        MODULE,
        BAR
        + """
        const reason = bar.element.querySelector(".threshold-reason");
        bar.setBatch(0, { status: "too_few_examples", more_images: null, images_left: 26, wrong_too_often: true });
        const wrong = reason.textContent;
        bar.setBatch(0, { status: "too_few_examples", more_images: null, images_left: 26 });
        return [wrong, reason.textContent];
        """,
    )
    assert shown == ["ui.boxreview.likely.unreachable", "ui.boxreview.likely.too_few"]


@needs_node
def test_the_bar_of_the_threshold_keeps_its_place_when_the_last_suggestion_is_answered():
    # the bar went away and the image grew into its room, so the image moved
    shown = dom_run(
        MODULE,
        BAR
        + """
        const count = bar.element.querySelector(".threshold-count");
        bar.setTally({ shown: 0, total: 0, acceptable: 0 });
        const gone = bar.element.hidden;
        bar.reserve(true);
        bar.refresh();
        const kept = [bar.element.hidden, bar.element.classList.contains("is-answered"), count.textContent, why.hidden];
        complete = true;
        bar.refresh();
        return { gone, kept, done: count.textContent };
        """,
    )
    assert shown == {
        "gone": True,
        "kept": [False, True, "ui.boxreview.threshold.answered", True],
        "done": "ui.boxreview.threshold.answered_done",
    }


def test_the_box_screen_reserves_the_bar_and_the_answered_bar_keeps_its_height():
    assert "s.threshold.reserve(s.answeredFor !== null)" in read_box_screen()
    assert ".box-threshold.is-answered { min-block-size: 66px; }" in read_label_css()


@needs_node
def test_a_typed_score_shows_boxes_from_it_the_keys_go_back_to_steps_and_accept_all_above_takes_it():
    shown = dom_run(
        MODULE,
        """
        const changes = [];
        const above = [];
        const bar = mod.createBoxThreshold({ projectId: "p1", onChange: (value) => changes.push(value), onAcceptAll() {}, onBatch() {}, onAbove: (score) => above.push(score) });
        document.body.append(bar.element);
        bar.setSteps([0, 0.3, 0.6]);
        bar.setCutoffInfo({ count: 6, likelyFrom: 0.6 });
        bar.setTally({ shown: 2, total: 2, acceptable: 1 });
        const field = bar.element.querySelector(".threshold-score");
        field.value = "0,45";
        field.dispatchEvent(new Event("change"));
        const typed = [bar.value(), changes.at(-1), field.value];
        bar.element.querySelector(".threshold-above").click();
        bar.step(-1);  // "[": one step fewer, from the step below the typed score
        return { typed, above, stepped: [bar.value(), field.value], actions: [...bar.element.querySelector(".threshold-actions").children].map((b) => b.className) };
        """,
    )
    assert shown["typed"] == [0.45, 0.45, "0.45"]
    assert shown["above"] == [0.45] and shown["stepped"] == [0.6, "0.60"]
    # "Accept all Likely" stays first and the main one; "Accept all above" is the link after it
    assert shown["actions"] == [
        "btn btn-secondary btn-sm threshold-batch",
        "btn btn-link btn-sm threshold-above",
    ]
