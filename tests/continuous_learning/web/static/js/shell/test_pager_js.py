# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "pager.js")


@needs_node
def test_the_pager_says_the_range_and_turns_its_buttons_off_at_the_ends():
    shown = dom_run(
        MODULE,
        """
        const steps = [];
        const pager = mod.createPager({ labelKey: "ui.data.trash.pages", onStep: (step) => steps.push(step) });
        const [previous, next] = pager.element.querySelectorAll("button");
        const state = () => ({ hidden: pager.element.hidden, previous: previous.disabled, next: next.disabled });
        pager.paint(0, 10, 10);
        const one = state();
        pager.paint(0, 100, 250);
        const start = state();
        next.click();
        pager.paint(200, 50, 250);
        const end = { ...state(), range: pager.element.querySelector("[role=status]").textContent };
        previous.click();
        return { one, start, end, steps, name: pager.element.getAttribute("aria-label") };
        """,
    )
    assert shown["one"]["hidden"] is True  # the whole list fits on one page
    assert shown["start"] == {"hidden": False, "previous": True, "next": False}
    assert shown["end"] == {"hidden": False, "previous": False, "next": True, "range": "ui.pager.range"}
    assert shown["steps"] == [1, -1] and shown["name"] == "ui.data.trash.pages"
