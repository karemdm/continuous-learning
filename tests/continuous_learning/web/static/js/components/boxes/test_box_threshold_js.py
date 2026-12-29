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
def test_accept_in_batch_is_off_and_says_why_in_view_and_the_bar_has_no_per_image_button_or_level_toggles():
    shown = dom_run(
        MODULE,
        BAR
        + """
        bar.setTally({ shown: 2, total: 2, acceptable: 0 });
        const buttons = [...bar.element.querySelectorAll("button")].filter((b) => !b.closest(".threshold-ask") && b.className.includes("btn-secondary"));
        return { described: batch.getAttribute("aria-describedby"), id: why.id, off: batch.disabled, buttons: buttons.length,
          why: [why.hidden, why.textContent], muted: why.classList.contains("muted"), levels: [...bar.levels()] };
        """,
    )
    assert shown["described"] == shown["id"] and shown["off"] is True and shown["muted"] is True
    # "Accept the Likely..." only: Mark complete accepts the Likely rest of the image
    assert shown["buttons"] == 1
    assert shown["why"] == [False, "ui.boxreview.accept_all.none"]
    assert shown["levels"] == ["likely", "uncertain"]  # the slider alone decides how many boxes are shown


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


def test_the_buttons_of_accept_in_batch_look_off():
    assert ".threshold-foot .btn:disabled { opacity: 0.55;" in read_label_css()


@needs_node
def test_the_hint_of_the_missing_images_is_an_estimate_and_says_when_the_project_has_too_few():
    shown = dom_run(
        MODULE,
        BAR
        + """
        bar.setBatch(0, { status: "too_few_examples", more_images: 50, images_left: 10 });
        const beyond = why.textContent;
        bar.setBatch(0, { status: "too_few_examples", more_images: 5, images_left: 10 });
        return [beyond, why.textContent, why.classList.contains("is-reason")];
        """,
    )
    assert shown == ["ui.boxreview.likely.beyond", "ui.boxreview.likely.more", True]
    for language in ("pt", "en"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        assert "ui.boxreview.likely.beyond" in words
        assert "pelo menos" not in words["ui.boxreview.likely.more.other"]
        assert "at least" not in words["ui.boxreview.likely.more.other"]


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
