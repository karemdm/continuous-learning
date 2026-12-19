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


@needs_node
def test_a_pager_of_many_pages_also_has_first_and_last():
    shown = dom_run(
        MODULE,
        """
        const calls = [];
        const pager = mod.createPager({ labelKey: "ui.activity.page.pages", onStep: (step) => calls.push(step), onEnd: (end) => calls.push(end) });
        const buttons = pager.element.querySelectorAll("button");
        pager.paint(25, 25, 60);
        const middle = buttons.map((button) => [button.textContent, button.disabled]);
        buttons[0].click();
        buttons[3].click();
        pager.paint(50, 10, 60);
        return { middle, calls, end: buttons.map((button) => button.disabled) };
        """,
    )
    assert shown["middle"] == [
        ["ui.pager.first", False],
        ["ui.pager.previous", False],
        ["ui.pager.next", False],
        ["ui.pager.last", False],
    ]
    assert shown["calls"] == ["first", "last"]
    assert shown["end"] == [False, False, True, True]
