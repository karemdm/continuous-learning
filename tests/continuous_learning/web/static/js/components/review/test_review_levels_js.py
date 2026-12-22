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
def test_dock_brings_the_buttons_of_acceptance_back_to_the_foot_only_when_they_left_it():
    shown = dom_run(
        MODULE,
        """
        const foot = document.createElement("div");
        const actions = document.createElement("div");
        const strip = document.createElement("div");
        const s = { foot, actions };
        mod.dock(s);
        const first = actions.parentElement === foot;
        strip.append(actions);
        mod.dock(s);
        return [first, actions.parentElement === foot, foot.children.length];
        """,
    )
    assert shown == [True, True, 1]
