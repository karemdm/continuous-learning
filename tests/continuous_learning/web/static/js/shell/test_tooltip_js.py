# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("shell", "tooltip.js")

SETUP = """
const windowListeners = {};
window.addEventListener = (type, fn) => { (windowListeners[type] ??= []).push(fn); };
window.removeEventListener = () => {};
const fireWindow = (type, props = {}) => {
  const event = new Event(type, { cancelable: true });
  for (const [name, value] of Object.entries(props)) Object.defineProperty(event, name, { value });
  (windowListeners[type] ?? []).forEach((fn) => fn(event));
  return event;
};
const fire = (target, type, props = {}) => {
  const event = Object.assign(new Event(type, { bubbles: true, cancelable: true }), props);
  target.dispatchEvent(event);
  return event;
};
const wait = (ms) => new Promise((done) => setTimeout(done, ms));
const control = (title, extra = {}) => {
  const button = document.createElement("button");
  if (title !== null) button.setAttribute("title", title);
  for (const [name, value] of Object.entries(extra)) button.setAttribute(name, value);
  document.body.append(button);
  return button;
};
const tip = () => document.body.querySelector("#cl-tooltip");
const visible = () => tip() !== null && !tip().hidden;
mod.initTooltips();
"""


@needs_node
def test_a_keyboard_focus_shows_the_tooltip_at_once_for_any_title():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const short = control("Save");
        fire(short, "focusin");
        const shown = { visible: visible(), text: tip().textContent, role: tip().getAttribute("role") };
        mod.hideTip();
        fire(control(null), "focusin");
        return { ...shown, untitledShown: visible() };
        """,
    )
    assert shown == {"visible": True, "text": "Save", "role": "tooltip", "untitledShown": False}


@needs_node
def test_a_mouse_pause_shows_a_long_title_and_a_short_one_keeps_the_browser_tooltip():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const short = control("Save it");
        const long = control("Save the labels of this image");
        fire(short, "pointerover", { pointerType: "mouse" });
        await wait(520);
        const afterShort = visible();
        fire(long, "pointerover", { pointerType: "mouse" });
        const right = visible();
        await wait(520);
        const penWait = control("Four words are enough");
        fire(penWait, "pointerover", { pointerType: "pen" });
        await wait(520);
        return { afterShort, right, afterLong: visible(), text: tip().textContent, words: mod.wordCount("  a  b c ") };
        """,
    )
    assert shown == {
        "afterShort": False,
        "right": False,
        "afterLong": True,
        "text": "Save the labels of this image",
        "words": 3,
    }


@needs_node
def test_a_long_press_on_a_touch_screen_shows_the_tooltip_and_the_tap_does_not_press_the_control():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const button = control("Save the labels of this image");
        fire(button, "pointerdown", { pointerType: "touch", clientX: 10, clientY: 10 });
        await wait(520);
        const pressed = visible();
        const click = fireWindow("click", { target: button });
        const scrolled = control("Another long title with words");
        fire(scrolled, "pointerdown", { pointerType: "touch", clientX: 10, clientY: 10 });
        fire(scrolled, "pointermove", { clientX: 10, clientY: 60 });
        await wait(520);
        return { pressed, clickPrevented: click.defaultPrevented, scrolledShown: tip().textContent };
        """,
    )
    assert shown["pressed"] is True and shown["clickPrevented"] is True
    assert shown["scrolledShown"] == "Save the labels of this image"


@needs_node
def test_the_tooltip_keeps_the_text_for_a_screen_reader_and_gives_the_title_back():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const button = control("Save the labels of this image", { "aria-describedby": "note" });
        const plain = control("Another title that is long");
        mod.showTip(button);
        const during = [button.getAttribute("title"), button.getAttribute("aria-describedby")];
        mod.hideTip();
        const after = [button.getAttribute("title"), button.getAttribute("aria-describedby"), tip().hidden];
        mod.showTip(plain);
        const plainDuring = plain.getAttribute("aria-describedby");
        mod.hideTip();
        return { during, after, plainDuring, plainBack: [plain.getAttribute("title"), plain.getAttribute("aria-describedby")] };
        """,
    )
    assert shown["during"] == [None, "note cl-tooltip"]
    assert shown["after"] == ["Save the labels of this image", "note", True]
    assert shown["plainDuring"] == "cl-tooltip"
    assert shown["plainBack"] == ["Another title that is long", None]


@needs_node
def test_escape_dismisses_the_tooltip_and_the_pointer_can_rest_on_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const button = control("Save the labels of this image");
        const idle = fireWindow("keydown", { key: "Escape" });
        mod.showTip(button);
        const other = fireWindow("keydown", { key: "a" });
        const stillThere = visible();
        const escape = fireWindow("keydown", { key: "Escape" });
        const hidden = !visible();
        mod.showTip(button);
        fire(button, "pointerout", { pointerType: "mouse", relatedTarget: null });
        fire(tip(), "pointerenter");
        await wait(300);
        const rested = visible();
        fire(tip(), "pointerleave");
        await wait(300);
        return { idle: idle.defaultPrevented, other: other.defaultPrevented, stillThere, escape: escape.defaultPrevented, hidden, rested, left: !visible() };
        """,
    )
    assert shown == {
        "idle": False,
        "other": False,
        "stillThere": True,
        "escape": True,
        "hidden": True,
        "rested": True,
        "left": True,
    }


@needs_node
def test_the_tooltip_sits_above_its_control_when_there_is_room_below_when_not_and_inside_a_modal():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const roomy = control("Save the labels of this image");
        roomy.rect = { left: 100, top: 300, right: 200, bottom: 330, width: 100, height: 30 };
        mod.showTip(roomy);
        const above = [tip().style.insetBlockStart, tip().style.insetInlineStart];
        const tight = control("Another long title with words");
        tight.rect = { left: 0, top: 20, right: 40, bottom: 50, width: 40, height: 30 };
        mod.showTip(tight);
        const below = [tip().style.insetBlockStart, tip().style.insetInlineStart];
        const dialog = document.createElement("dialog");
        dialog.setAttribute("open", "");
        const inside = document.createElement("button");
        inside.setAttribute("title", "A title inside a dialog");
        dialog.append(inside);
        document.body.append(dialog);
        mod.showTip(inside);
        return { above, below, parent: tip().parentNode === dialog };
        """,
    )
    assert shown == {"above": ["194px", "100px"], "below": ["56px", "8px"], "parent": True}


def test_the_tooltip_is_a_floating_panel_in_the_style_sheet():
    css = read_static("css", "shell.css")
    rule = css[css.index(".tooltip {") :]
    assert "position: fixed;" in rule and "background: var(--float-bg);" in rule
    assert ".tooltip[hidden] { display: none; }" in css


@needs_node
def test_the_tooltip_goes_away_when_its_control_is_removed_or_a_dialog_opens_over_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const removed = control("Actions of the project");
        fire(removed, "focusin");
        const before = visible();
        removed.remove();
        await wait(260);
        const afterRemoved = visible();
        const covered = control("Download the weights of this model");
        mod.showTip(covered);
        const dialog = document.createElement("dialog");
        dialog.setAttribute("open", "");
        document.body.append(dialog);
        await wait(260);
        return { before, afterRemoved, afterDialog: visible(), title: covered.getAttribute("title") };
        """,
    )
    assert shown == {
        "before": True,
        "afterRemoved": False,
        "afterDialog": False,
        "title": "Download the weights of this model",
    }
