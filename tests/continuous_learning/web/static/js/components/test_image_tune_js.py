# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "image-tune.js")

PAGE = """
const changes = [];
const toggles = [];
const make = (projectId = "p1") => mod.createImageTune({
  projectId, onChange: (v) => changes.push(v), onToggle: (v) => toggles.push(v),
});
const slide = (tune, name, value) => {
  const input = tune.element.querySelector(`#tune-${name}`);
  input.value = String(value);
  input.dispatchEvent(new Event("input"));
};
"""


@needs_node
def test_a_new_panel_is_closed_unadjusted_and_tells_the_page_the_original_view():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const tune = make();
        return { open: tune.isOpen(), adjusted: tune.isAdjusted(), changes,
          badgeHidden: tune.badge.hidden, resetOff: tune.element.querySelector(".tune-actions button").disabled };
        """,
    )
    assert shown == {
        "open": False,
        "adjusted": False,
        "changes": [None],
        "badgeHidden": True,
        "resetOff": True,
    }


@needs_node
def test_moving_a_slider_reports_the_values_shows_the_badge_and_keeps_them_for_the_project():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const tune = make();
        slide(tune, "brightness", 130);
        const saved = JSON.parse(localStorage.getItem("cl.image_tune_p1"));
        const again = make();
        return { last: changes[1], adjusted: tune.isAdjusted(), badge: tune.badge.hidden, saved,
          output: tune.element.querySelector("output").textContent, restored: changes.at(-1), other: (() => {
            const fresh = make("p2"); return fresh.isAdjusted(); })() };
        """,
    )
    assert shown["last"] == {"brightness": 130, "contrast": 100, "gamma": 1}
    assert shown["adjusted"] is True and shown["badge"] is False
    assert shown["saved"]["brightness"] == 130
    assert shown["output"] == "130%"
    assert shown["restored"] == shown["last"] and shown["other"] is False


@needs_node
def test_reset_and_the_badge_go_back_to_the_original_image():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const tune = make();
        slide(tune, "contrast", 200);
        slide(tune, "gamma", 1.5);
        tune.reset();
        const afterReset = { adjusted: tune.isAdjusted(), last: changes.at(-1), saved: localStorage.getItem("cl.image_tune_p1") };
        slide(tune, "gamma", 2);
        tune.badge.click();
        return { afterReset, afterBadge: changes.at(-1), gamma: tune.element.querySelector("#tune-gamma").value };
        """,
    )
    assert shown["afterReset"]["adjusted"] is False and shown["afterReset"]["last"] is None
    assert shown["afterBadge"] is None and shown["gamma"] == "1"


@needs_node
def test_open_close_toggle_and_escape_tell_the_page_and_focus_the_first_slider():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const tune = make();
        tune.open();
        const focused = document.activeElement === tune.element.querySelector("#tune-brightness");
        tune.toggle();
        const afterToggle = tune.isOpen();
        tune.open();
        tune.element.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true }), { key: "Escape" }));
        return { focused, afterToggle, afterEscape: tune.isOpen(), toggles };
        """,
    )
    assert shown == {
        "focused": True,
        "afterToggle": False,
        "afterEscape": False,
        "toggles": [True, False, True, False],
    }
