# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_box_screen

MODULE = ("components", "draw-sheet.js")
MODE_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "draw-mode.js").as_uri())

KEY = """
const key = (target, name) => {
  const event = Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name });
  target.dispatchEvent(event);
  return event;
};
"""


@needs_node
def test_the_class_sheet_has_three_detents_and_esc_closes_only_the_sheet():
    shown = dom_run(
        MODULE,
        KEY
        + """
        const stage = document.createElement("section");
        let stageKeys = 0;
        stage.addEventListener("keydown", (event) => { stageKeys += event.key === "Escape" ? 1 : 0; });
        const closed = [];
        const sheet = mod.createDrawSheet({ stage, onClose: () => closed.push(true) });
        const home = document.createElement("div");
        const picker = document.createElement("div");
        home.append(picker);
        sheet.open(picker, home);
        const panel = stage.querySelector(".draw-sheet");
        const opened = [sheet.isOpen(), panel.getAttribute("role"), panel.dataset.detent, picker.parentNode === home];
        key(stage.querySelector(".draw-grab"), "ArrowUp");
        const up = panel.dataset.detent;
        key(panel, "Escape");
        return {
          detents: mod.DETENTS, nearest: [0.1, 0.3, 0.5, 0.7, 0.95].map(mod.nearestDetent),
          opened, up, after: [sheet.isOpen(), picker.parentNode === home, closed.length, stageKeys],
        };
        """,
    )
    assert shown["detents"] == [0.25, 0.6, 0.9]
    assert shown["nearest"] == [-1, 0, 1, 1, 2]  # dragged under the lowest detent, it closes
    assert shown["opened"] == [True, "dialog", "1", False]
    assert shown["up"] == "2"
    # Esc closes the sheet and stops there, so Draw mode stays open; the picker goes back home
    assert shown["after"] == [False, True, 1, 0]


@needs_node
def test_draw_mode_moves_the_picker_of_the_classes_tab_into_the_sheet_and_follows_the_selection():
    shown = dom_run(
        MODULE,
        """
        window.addEventListener = () => {};
        window.history = { state: null, pushState(state) { this.state = state; }, back() {} };
        window.matchMedia = (media) => ({ matches: true, media, addEventListener() {}, removeEventListener() {} });
        const modes = await import("""
        + MODE_URL
        + """);
        const calls = [];
        const stage = document.createElement("section");
        const work = document.createElement("div");
        stage.append(work);
        const draw = modes.createDrawMode({
          stage, work, signal: new AbortController().signal, tools: ["select"], onOpen() {}, onClose() {}, onTool() {},
          onUndo() {}, onComplete() {}, onPeek() {}, onDuplicate: () => calls.push("duplicate"), onDelete: () => calls.push("delete"),
          moreItems: () => [],
        });
        const home = document.createElement("div");
        const picker = document.createElement("div");
        home.append(picker);
        draw.setPicker(picker, home);
        draw.open();
        const actions = stage.querySelector(".draw-actions");
        const hidden = actions.hidden;
        draw.update({ canUndo: true, complete: false, selected: true });
        const buttons = actions.children.map((button) => button.className.split(" ").at(-1));
        stage.querySelector(".draw-action-duplicate").click();
        stage.querySelector(".draw-action-delete").click();
        stage.querySelector(".draw-action-class").click();
        const inSheet = picker.closest(".draw-sheet") !== null;
        draw.closeSheet();
        return { hidden, shown: !actions.hidden, buttons, calls, inSheet, back: picker.parentNode === home };
        """,
    )
    assert shown["hidden"] is True and shown["shown"] is True
    assert shown["buttons"] == ["draw-action-class", "draw-action-duplicate", "draw-action-delete"]
    assert shown["calls"] == ["duplicate", "delete"]
    assert shown["inSheet"] is True and shown["back"] is True


def test_the_box_screen_gives_draw_mode_its_picker_and_its_selection():
    screen = read_box_screen()
    assert "s.draw.setPicker(s.picker.element" in screen and "s.draw.closeSheet();" in screen
    assert "selected: box !== null" in screen  # the action bar follows the selection
