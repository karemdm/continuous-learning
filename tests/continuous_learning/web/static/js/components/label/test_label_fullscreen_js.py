# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-fullscreen.js")

PAGE = """
const asked = [];
let resized = 0;
window.dispatchEvent = (event) => { resized += event.type === "resize" ? 1 : 0; };
document.documentElement.requestFullscreen = () => { asked.push("enter"); document.fullscreenElement = document.documentElement; return Promise.resolve(); };
document.exitFullscreen = () => { asked.push("leave"); document.fullscreenElement = null; return Promise.resolve(); };
const button = document.createElement("button");
document.body.append(button);
const controller = new AbortController();
mod.mountFullscreen(button, controller.signal);
const escape = (used = false) => {
  const event = Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: "Escape" });
  if (used) { event.preventDefault(); }
  document.dispatchEvent(event);
};
const later = () => new Promise((done) => setTimeout(done, 5));
const state = () => ({ full: mod.isFull(), pressed: button.getAttribute("aria-pressed"), label: button.getAttribute("aria-label") });
"""


@needs_node
def test_the_button_enters_and_leaves_and_asks_the_browser_for_real_full_screen():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const before = state();
        button.click();
        const inside = { ...state(), body: document.body.hasAttribute(mod.FULL_ATTRIBUTE) };
        button.click();
        return { before, inside, after: state(), asked, resized };
        """,
    )
    assert shown["before"] == {"full": False, "pressed": "false", "label": "ui.label.full.enter"}
    assert shown["inside"] == {"full": True, "pressed": "true", "label": "ui.label.full.leave", "body": True}
    assert shown["after"]["full"] is False and shown["asked"] == ["enter", "leave"] and shown["resized"] == 2


@needs_node
def test_the_browser_leaving_full_screen_shows_the_bars_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.toggleFull(button);
        document.fullscreenElement = null;
        document.dispatchEvent(new Event("fullscreenchange"));
        return state();
        """,
    )
    assert shown == {"full": False, "pressed": "false", "label": "ui.label.full.enter"}


@needs_node
def test_a_refused_full_screen_still_hides_the_bars_and_a_free_escape_leaves():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        document.documentElement.requestFullscreen = () => Promise.reject(new Error("refused"));
        mod.enterFull(button);
        await later();
        const kept = mod.isFull();
        escape(true);
        await later();
        const used = mod.isFull();
        escape();
        await later();
        return { kept, used, free: mod.isFull() };
        """,
    )
    assert shown == {"kept": True, "used": True, "free": False}


@needs_node
def test_an_escape_with_a_dialog_open_keeps_full_screen():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        document.documentElement.requestFullscreen = undefined;
        mod.enterFull(button);
        const dialog = document.createElement("dialog");
        dialog.setAttribute("open", "");
        document.body.append(dialog);
        escape();
        await later();
        return mod.isFull();
        """,
    )
    assert shown is True


@needs_node
def test_leaving_the_page_shows_the_bars_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.enterFull(button);
        controller.abort();
        return { full: mod.isFull(), asked };
        """,
    )
    assert shown == {"full": False, "asked": ["enter", "leave"]}


@needs_node
def test_a_page_without_the_button_mounts_nothing():
    shown = dom_run(
        MODULE,
        "mod.mountFullscreen(null, new AbortController().signal); return document.body.hasAttribute(mod.FULL_ATTRIBUTE);",
    )
    assert shown is False
