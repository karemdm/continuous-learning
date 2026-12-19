# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_box_screen, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "draw-mode.js")

SETUP = """
const windowListeners = {};
window.addEventListener = (type, fn) => { (windowListeners[type] ??= []).push(fn); };
window.removeEventListener = () => {};
const fire = (type) => (windowListeners[type] ?? []).forEach((fn) => fn(new Event(type)));
const history = [];
window.history = {
  state: null,
  pushState(state) { history.push(["push", state]); this.state = state; },
  back() { history.push(["back"]); this.state = null; fire("popstate"); },
};
const queries = [];
let fine = true;
window.matchMedia = (query) => { queries.push(query); return { get matches() { return fine; }, media: query, addEventListener() {}, removeEventListener() {} }; };
const calls = [];
const note = (name) => (...args) => calls.push([name, ...args.filter((arg) => typeof arg !== "object")]);
const make = () => {
  const stage = document.createElement("section");
  const work = document.createElement("div");
  stage.append(work);
  document.body.append(stage);
  const draw = mod.createDrawMode({
    stage, work, signal: new AbortController().signal, tools: ["select", "box", "pan"],
    onOpen: note("open"), onClose: note("close"), onTool: note("tool"), onUndo: note("undo"), onComplete: note("complete"),
    onPeek: note("peek"), onDuplicate: note("duplicate"), onDelete: note("delete"), moreItems: () => [],
  });
  return { stage, work, draw };
};
"""


@needs_node
def test_draw_mode_is_offered_only_to_a_finger_and_its_back_gesture_takes_one_history_entry():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        fine = false;
        const { stage, draw } = make();
        const refused = draw.open();
        fine = true;
        draw.enter.click();
        const opened = [draw.isOpen(), stage.classList.contains("is-draw"), document.body.classList.contains("is-drawing")];
        fire("popstate");  // the back gesture of the browser
        const back = [draw.isOpen(), document.body.classList.contains("is-drawing")];
        draw.open();
        stage.querySelector(".draw-close").click();
        return { query: queries[0], wanted: mod.DRAW_QUERY, refused, opened, back, closed: draw.isOpen(), history, calls };
        """,
    )
    assert (
        shown["query"] == shown["wanted"] == "(max-width: 767px), (pointer: coarse) and (max-width: 1099px)"
    )
    assert shown["refused"] is False
    assert shown["opened"] == [True, True, True] and shown["back"] == [False, False]
    assert shown["closed"] is False
    # the back gesture already took its entry; Close takes the one it pushed
    assert shown["history"] == [["push", {"draw": True}], ["push", {"draw": True}], ["back"]]
    assert shown["calls"] == [["open"], ["close"], ["open"], ["close"]]


@needs_node
def test_draw_mode_has_a_top_bar_and_a_bottom_bar_of_five_slots_that_reach_the_screen():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { stage, draw } = make();
        const slots = stage.querySelector(".draw-bar").children.map((slot) => slot.className.split(" ").find((name) => name.startsWith("draw-") && name !== "draw-button" && name !== "draw-pop"));
        stage.querySelector(".draw-undo").click();
        stage.querySelector(".draw-complete").click();
        const peek = stage.querySelector(".draw-peek");
        peek.dispatchEvent(new Event("pointerdown"));
        peek.dispatchEvent(new Event("pointerup"));
        draw.update({ canUndo: false, complete: true, selected: false });
        stage.querySelector(".draw-tool").click();
        const tiles = stage.querySelectorAll(".draw-tile").map((tile) => tile.dataset.tool);
        stage.querySelector('.draw-tile[data-tool="box"]').click();
        return {
          top: stage.firstElementChild.className, slots, tiles, calls,
          undo: stage.querySelector(".draw-undo").disabled,
          complete: stage.querySelector(".draw-complete").getAttribute("aria-pressed"),
          looks: [".draw-complete", ".draw-done"].map((name) => stage.querySelector(`${name} path`).getAttribute("d")),
        };
        """,
    )
    assert shown["top"] == "draw-top"
    assert shown["slots"] == ["draw-pop-tool", "draw-class", "draw-undo", "draw-complete", "draw-done"]
    assert shown["tiles"] == ["select", "box", "pan"]
    assert shown["calls"] == [["undo"], ["complete"], ["peek", True], ["peek", False], ["tool", "box"]]
    assert shown["undo"] is True and shown["complete"] == "true"
    assert shown["looks"][0] != shown["looks"][1]  # Complete and Done do not look alike


def test_the_styles_of_draw_mode_fill_a_phone_and_keep_the_slots_large():
    css = read_static("css", "draw.css")
    assert "@media (max-width: 767px), (pointer: coarse) and (max-width: 1099px)" in css
    assert "block-size: 100dvh;" in css and "env(safe-area-inset-bottom" in css
    assert "overscroll-behavior: none" in css
    assert "min-block-size: 44px" in css
    base = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    assert "/static/css/draw.css" in base


def test_the_box_screen_opens_draw_mode_on_a_double_tap_and_stops_the_swipe_while_drawing():
    screen = read_box_screen()
    assert "onDoubleTap: () => !s.draw.isOpen() && s.draw.open()" in screen
    assert "if (!s.draw.isOpen()) {\n    s.queue.move(step);\n  }" in screen
    assert "s.draw.close()" in screen  # Esc leaves when nothing else is to be cancelled
