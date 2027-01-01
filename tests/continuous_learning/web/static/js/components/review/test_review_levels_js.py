# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "review-levels.js")


@needs_node
def test_the_ends_of_the_slider_are_built_and_take_their_words():
    shown = dom_run(
        MODULE,
        """
        const s = {};
        mod.buildEnds(s);
        mod.paintEnds(s, { few: "ui.boxreview.threshold.few", many: "ui.boxreview.threshold.many" });
        return [s.few.className, s.few.textContent, s.many.textContent, "toggles" in s];
        """,
    )
    assert shown == ["threshold-end", "ui.boxreview.threshold.few", "ui.boxreview.threshold.many", False]


@needs_node
def test_return_focus_goes_back_to_the_element_that_had_it_once_and_skips_a_removed_one():
    shown = dom_run(
        MODULE,
        """
        const other = document.createElement("button");
        const from = document.createElement("button");
        document.body.append(other, from);
        const s = { askFrom: from };
        other.focus();
        mod.returnFocus(s);
        const back = document.activeElement === from;
        const gone = document.createElement("button");
        other.focus();
        mod.returnFocus({ askFrom: gone });
        return [back, s.askFrom, document.activeElement === other];
        """,
    )
    assert shown == [True, None, True]


@needs_node
def test_the_batch_button_names_the_job_the_task_or_the_whole_project():
    shown = dom_run(
        MODULE,
        """
        return [null, { task: 2, job: null }, { task: 2, job: 3 }].map((scope) => mod.batchText(scope));
        """,
    )
    assert shown == [f"ui.likelybatch.button.{reach}" for reach in ("project", "task", "job")]


@needs_node
def test_a_long_reason_leaves_a_short_line_and_goes_whole_behind_the_question_mark():
    shown = dom_run(
        MODULE,
        """
        const s = { why: document.createElement("span") };
        const extra = document.createElement("p");
        mod.buildInfo(s, extra);
        const say = (text, long) => {
          mod.paintWhy(s, text, long, "ui.boxreview.likely.none");
          return [s.why.textContent, s.why.hidden, s.reason.textContent, s.reason.hidden];
        };
        const parts = [s.infoPanel.hidden, s.infoPanel.lastChild === extra, s.infoButton.getAttribute("aria-controls") === s.infoPanel.id];
        return { parts, long: say("ui.boxreview.likely.too_few", true), short: say("ui.boxreview.accept_all.none", false),
          none: say("", true), label: s.infoButton.getAttribute("aria-label") };
        """,
    )
    assert shown["parts"] == [True, True, True]
    assert shown["long"] == ["ui.boxreview.likely.none", False, "ui.boxreview.likely.too_few", False]
    assert shown["short"] == ["ui.boxreview.accept_all.none", False, "", True]
    assert shown["none"] == ["", True, "", True]
    assert shown["label"] == "ui.review.threshold_info"
