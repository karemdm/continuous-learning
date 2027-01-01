# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("shell", "keymap-settings.js")
HOTKEYS = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()

PAGE = """
const hotkeys = await import("HOTKEYS_URL");
hotkeys.declareHotkeys([
  { id: "t_one", codes: ["KeyQ"], label: "Q", description: () => "One" },
  { id: "t_two", codes: ["KeyW"], label: "W", description: () => "Two" },
]);
const host = document.createElement("div");
document.body.append(host);
globalThis.leave = new AbortController();
mod.showKeymap(host, leave.signal);
const rows = () => host.querySelectorAll("li.keymap-row");
const row = (index) => rows()[index];
const buttons = (index) => row(index).querySelectorAll("button");
const status = () => host.querySelector(".keymap-status").textContent;
const keys = (index) => row(index).querySelector("kbd").textContent;
const press = (code, shiftKey = false) => document.dispatchEvent({
  type: "keydown", code, shiftKey, preventDefault() {}, stopPropagation() {},
});
const remap = (index, code) => { buttons(index)[0].click(); press(code); };
""".replace("HOTKEYS_URL", HOTKEYS)


@needs_node
def test_the_list_shows_each_command_with_its_keys_and_no_reset_until_a_key_changes():
    seen = dom_run(
        MODULE,
        PAGE
        + """
return {
  names: rows().map((r) => r.querySelector(".keymap-name").textContent),
  keys: [keys(0), keys(1)],
  resets: host.querySelectorAll(".keymap-reset").length,
  resetAllHidden: host.querySelector("p:last-child button").hidden,
  notes: [...host.querySelectorAll("p.muted")].map((p) => p.textContent),
  intro: host.querySelector("p.muted").textContent,
  change: buttons(0)[0].getAttribute("data-change"),
};
""",
    )
    assert seen["names"] == ["One", "Two"]
    assert seen["keys"] == ["Q", "W"]
    assert seen["resets"] == 0
    assert "ui.keymap.fixed" in seen["notes"]  # says which keys cannot be changed
    assert seen["resetAllHidden"] is True
    assert seen["intro"] == "ui.keymap.intro"
    assert seen["change"] == "t_one"


@needs_node
def test_choosing_change_waits_for_a_key_and_the_next_key_becomes_the_shortcut():
    seen = dom_run(
        MODULE,
        PAGE
        + """
buttons(0)[0].click();
const waiting = { keys: keys(0), status: status(), pressed: buttons(0)[0].getAttribute("aria-pressed") };
press("ShiftLeft");
const stillWaiting = keys(0);
press("Semicolon");
return {
  waiting, stillWaiting, keys: keys(0), status: status(), resets: host.querySelectorAll(".keymap-reset").length,
  stored: localStorage.getItem("cl.keymap"), other: keys(1),
};
""",
    )
    assert seen["waiting"] == {"keys": "ui.keymap.press", "status": "ui.keymap.press", "pressed": "true"}
    assert seen["stillWaiting"] == "ui.keymap.press"
    assert seen["keys"] == ";"
    assert seen["status"] == "ui.keymap.saved"
    assert seen["resets"] == 1
    assert seen["stored"] == '{"t_one":{"code":"Semicolon","shift":false}}'
    assert seen["other"] == "W"


@needs_node
def test_a_key_another_command_has_is_refused_and_so_is_a_fixed_label_key():
    seen = dom_run(
        MODULE,
        PAGE
        + """
remap(0, "KeyW");
const command = { status: status(), keys: keys(0), notice: row(0).querySelector(".keymap-notice").textContent };
press("KeyD");
const page = { status: status(), keys: keys(0) };
const saved = localStorage.getItem("cl.keymap");
press("Semicolon");  // the row still waits: the next key is taken without clicking Change again
return { command, page, stored: saved, after: keys(0), cleared: row(0).querySelector(".keymap-notice") === null };
""",
    )
    assert seen["command"] == {
        "status": "ui.keymap.conflict",
        "keys": "ui.keymap.press",
        "notice": "ui.keymap.conflict",
    }
    assert seen["page"] == {"status": "ui.keymap.conflict_page", "keys": "ui.keymap.press"}
    assert seen["stored"] in (None, "{}")
    assert seen["after"] == ";" and seen["cleared"]


@needs_node
def test_escape_cancels_a_reserved_key_is_refused_and_tab_keeps_moving_the_focus():
    seen = dom_run(
        MODULE,
        PAGE
        + """
remap(0, "Escape");
const escape = { status: status(), keys: keys(0) };
remap(0, "Space");
const reserved = { status: status(), keys: keys(0) };
remap(0, "Tab");
const tab = { status: status(), keys: keys(0) };
press("Semicolon");
return { escape, reserved, tab, after: keys(0) };
""",
    )
    assert seen["escape"] == {"status": "", "keys": "Q"}
    assert seen["reserved"] == {"status": "ui.keymap.reserved", "keys": "ui.keymap.press"}
    assert seen["tab"]["keys"] == "Q"
    assert seen["after"] == "Q"


@needs_node
def test_reset_gives_one_key_back_and_reset_all_gives_every_key_back():
    seen = dom_run(
        MODULE,
        PAGE
        + """
remap(0, "Semicolon");
remap(1, "Quote");
const changed = [keys(0), keys(1)];
buttons(0)[1].click();
const one = { keys: [keys(0), keys(1)], status: status() };
const resetAll = host.querySelectorAll("button").at(-1);
resetAll.click();
return {
  changed, one, all: [keys(0), keys(1)], status: status(), stored: localStorage.getItem("cl.keymap"),
  off: host.querySelectorAll(".keymap-reset").length,
};
""",
    )
    assert seen["changed"] == [";", "'"]
    assert seen["one"] == {"keys": ["Q", "'"], "status": "ui.keymap.reset_done"}
    assert seen["all"] == ["Q", "W"]
    assert seen["status"] == "ui.keymap.reset_all_done"
    assert seen["stored"] == "{}"
    assert seen["off"] == 0


@needs_node
def test_the_list_is_drawn_again_when_the_language_changes_until_its_page_is_left():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const before = host.querySelector("p.muted").textContent;
host.querySelector("p.muted").textContent = "stale";
document.dispatchEvent(new Event("cl:language"));
const redrawn = host.querySelector("p.muted").textContent;
leave.abort();
host.querySelector("p.muted").textContent = "stale";
document.dispatchEvent(new Event("cl:language"));
return { before, redrawn, detached: host.querySelector("p.muted").textContent };
""",
    )
    assert seen == {"before": "ui.keymap.intro", "redrawn": "ui.keymap.intro", "detached": "stale"}


@needs_node
def test_the_key_is_kept_as_pressed_and_a_sequence_or_ctrl_says_what_stays():
    seen = dom_run(
        MODULE,
        PAGE.replace(
            '{ id: "t_two", codes: ["KeyW"], label: "W", description: () => "Two" },',
            '{ id: "t_two", codes: ["Slash"], shift: true, label: "?", description: () => "Help" },\n'
            '  { id: "t_seq", codes: ["KeyD"], after: "KeyG", label: "g d", description: () => "Data" },\n'
            '  { id: "t_mod", codes: ["KeyK"], mod: true, label: "Ctrl / ⌘ + K", description: () => "Find" },',
        )
        + """
remap(1, "F2");
const plain = keys(1);
buttons(1)[0].click(); press("F3", true);
const shifted = keys(1);
buttons(2)[0].click();
const after = status();
press("F4");
const sequence = keys(2);
buttons(3)[0].click();
return { plain, shifted, after, sequence, mod: status(), stored: JSON.parse(localStorage.getItem("cl.keymap")) };
""",
    )
    assert seen["plain"] == "F2"  # Shift of the old key is not kept: F2 alone opens the list
    assert seen["shifted"] == "Shift + F3"
    assert (seen["after"], seen["sequence"]) == ("ui.keymap.press_after", "g F4")
    assert seen["mod"] == "ui.keymap.press_mod"
    assert seen["stored"] == {"t_two": {"code": "F3", "shift": True}, "t_seq": {"code": "F4", "shift": False}}


@needs_node
def test_the_keymap_follows_the_language_only_while_its_page_is_open():
    shown = dom_run(
        MODULE,
        """
        const heard = [];
        const hear = document.addEventListener.bind(document);
        document.addEventListener = (type, fn, options) => { heard.push([type, Boolean(options?.signal)]); hear(type, fn, options); };
const host = document.createElement("div");
        document.body.append(host);
        mod.showKeymap(host, new AbortController().signal);

        return heard.filter(([type]) => type === "cl:language");
        """,
    )
    assert shown == [["cl:language", True]]
