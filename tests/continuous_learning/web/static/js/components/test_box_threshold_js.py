# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_box_screen, read_label_css

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "box-threshold.js")

BAR = """
const bar = mod.createBoxThreshold({ projectId: "p1", onChange() {}, onAcceptAll() {}, onBatch() {} });
document.body.append(bar.element);
const why = bar.element.querySelector(".threshold-why");
const accept = bar.element.querySelector(".threshold-accept");
const batch = bar.element.querySelector(".threshold-batch");
bar.setSteps([0.9, 0.5]);
"""


@needs_node
def test_the_buttons_of_accept_in_batch_are_off_and_say_why_in_view():
    shown = dom_run(
        MODULE,
        BAR
        + """
        bar.setTally({ shown: 2, total: 2, acceptable: 0 });
        return { described: [accept.getAttribute("aria-describedby"), batch.getAttribute("aria-describedby")], id: why.id,
          off: [accept.disabled, batch.disabled], why: [why.hidden, why.textContent], muted: why.classList.contains("muted") };
        """,
    )
    assert shown["described"] == [shown["id"], shown["id"]]
    assert shown["off"] == [True, True] and shown["muted"] is True
    assert shown["why"] == [False, "ui.boxreview.accept_all.none"]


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
        return { gone, kept: [bar.element.hidden, bar.element.classList.contains("is-answered"), count.textContent, why.hidden] };
        """,
    )
    assert shown == {"gone": True, "kept": [False, True, "ui.boxreview.threshold.answered", True]}


def test_the_box_screen_reserves_the_bar_and_the_answered_bar_keeps_its_height():
    assert "s.threshold.reserve(s.answeredFor !== null)" in read_box_screen()
    assert ".box-threshold.is-answered { min-block-size: 66px; }" in read_label_css()
