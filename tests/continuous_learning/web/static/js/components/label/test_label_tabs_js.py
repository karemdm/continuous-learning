# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-tabs.js")

PAGE = """
const chosen = [];
let infoCount = 3;
const build = (initial = "classes", tabs = null) => {
  const panels = { classes: document.createElement("div"), info: document.createElement("div"), shapes: document.createElement("div") };
  const list = tabs ?? [
    { id: "classes", label: "ui.tabs.classes", panel: panels.classes },
    { id: "info", label: "ui.tabs.info", panel: panels.info, count: () => infoCount },
    { id: "shapes", label: "ui.tabs.shapes", panel: panels.shapes, count: () => null },
  ];
  const view = mod.createLabelTabs({ tabs: list, initial, onChange: (id) => chosen.push(id) });
  return { view, panels, buttons: view.element.querySelectorAll("button") };
};
const key = (view, name) => {
  const event = Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name });
  view.element.querySelector(".tabs").dispatchEvent(event);
  return event.defaultPrevented;
};
"""


@needs_node
def test_only_the_initial_tab_panel_is_visible_and_the_tabs_are_wired_for_accessibility():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { view, panels, buttons } = build("info");
        return { current: view.current(), hidden: Object.values(panels).map((p) => p.hidden),
          selected: buttons.map((b) => b.getAttribute("aria-selected")), tabindex: buttons.map((b) => b.tabIndex),
          label: panels.info.getAttribute("aria-labelledby") === buttons[1].id,
          controls: buttons[1].getAttribute("aria-controls") === panels.info.id, role: panels.info.getAttribute("role") };
        """,
    )
    assert shown["current"] == "info" and shown["hidden"] == [True, False, True]
    assert shown["selected"] == ["false", "true", "false"] and shown["tabindex"] == [-1, 0, -1]
    assert shown["label"] is True and shown["controls"] is True and shown["role"] == "tabpanel"


@needs_node
def test_an_unknown_initial_tab_falls_back_to_the_first_one():
    shown = dom_run(MODULE, PAGE + 'return build("missing").view.current();')
    assert shown == "classes"


@needs_node
def test_clicking_a_tab_shows_it_focuses_it_and_tells_the_page_while_show_by_code_does_not():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { view, buttons, panels } = build();
        buttons[1].click();
        const afterClick = { current: view.current(), chosen: [...chosen], focus: document.activeElement === buttons[1],
          panel: panels.info.hidden };
        view.show("shapes");
        view.show("nope");
        return { afterClick, current: view.current(), chosen };
        """,
    )
    assert shown["afterClick"] == {"current": "info", "chosen": ["info"], "focus": True, "panel": False}
    assert shown["current"] == "shapes" and shown["chosen"] == ["info"]


@needs_node
def test_a_tab_chosen_by_code_is_scrolled_into_view_so_it_is_never_cut_off():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { view, buttons } = build();
        const seen = [];
        buttons.forEach((b, i) => { b.scrollIntoView = (options) => seen.push([i, options.inline]); });
        view.show("info");
        return seen;
        """,
    )
    assert shown == [[1, "nearest"]]


@needs_node
def test_a_count_is_a_badge_after_the_name_none_at_zero_and_refresh_reads_it_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { view, buttons } = build();
        const first = buttons.map((b) => b.textContent);
        infoCount = 9;
        view.refresh();
        const nine = buttons[1].querySelector(".count").textContent;
        infoCount = 0;
        view.refresh();
        return { first, info: nine, zero: buttons[1].querySelector(".count"), noCount: buttons[2].querySelector(".count") };
        """,
    )
    assert shown["first"] == ["ui.tabs.classes", "ui.tabs.info3", "ui.tabs.shapes"]
    assert shown["info"] == "9" and shown["zero"] is None and shown["noCount"] is None


@needs_node
def test_arrow_keys_wrap_around_and_home_and_end_jump():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { view } = build();
        const steps = [];
        for (const name of ["ArrowRight", "ArrowRight", "ArrowRight", "ArrowLeft", "End", "Home"]) {
          key(view, name);
          steps.push(view.current());
        }
        return { steps, other: key(view, "x"), chosen: chosen.length };
        """,
    )
    assert shown["steps"] == ["info", "shapes", "classes", "shapes", "shapes", "classes"]
    assert shown["other"] is False and shown["chosen"] == 6
