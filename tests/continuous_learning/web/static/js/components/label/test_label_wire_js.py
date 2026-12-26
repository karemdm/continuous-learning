from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "label", "label-wire.js")


def url(*parts):
    return STATIC_DIR.joinpath("js", *parts).as_uri()


SETUP = """
window.addEventListener = () => {};
const hotkeys = await import("HOTKEYS");
const { CHECKING } = await import("FILTER");
hotkeys.initHotkeys();
const calls = [];
const makeScreen = (over = {}) => ({
  signal: new AbortController().signal,
  classes: [{ id: "c1" }, { id: "c2" }],
  byId: new Map(),
  recent: [],
  filter: { kind: "all" },
  reviewFilter: { newer: () => null, show: () => calls.push("newer") },
  queue: {
    current: () => ({ id: "img" }),
    move: (step) => calls.push(`move:${step}`),
    goTo: (at) => calls.push(`goTo:${at}`),
  },
  canvas: { zoomBy: (step) => calls.push(`zoom:${step}`), fit: () => calls.push("fit") },
  tabs: { current: () => "classes", show: (name) => calls.push(`tab:${name}`) },
  picker: { focusSearch: (seed) => calls.push(`search:${seed}`) },
  flag: { focus: () => calls.push("flag") },
  notes: { open: () => calls.push("notes"), keyText: () => "ui.notes.key_image" },
  check: { screen: { labeled: () => { calls.push("confirm"); return false; } }, saving: new Set() },
  ...over,
});
const press = (code, key, extra = {}) => {
  const event = new Event("keydown", { bubbles: true, cancelable: true });
  const plain = { shiftKey: false, ctrlKey: false, metaKey: false, altKey: false };
  Object.assign(event, { code, key, ...plain, ...extra });
  document.dispatchEvent(event);
  return event.defaultPrevented;
};
""".replace("HOTKEYS", url("shell", "hotkeys.js")).replace("FILTER", url("shell", "image-filter.js"))


@needs_node
def test_shift_m_flags_the_image_and_plain_m_and_the_other_keys_keep_their_own_meaning():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const region = document.createElement("div");
        region.id = "toasts";
        document.body.append(region);
        globalThis.fetch = async (path, init) => {
          calls.push(`flag:${path}`);
          const ids = JSON.parse(init.body).ids;
          return { ok: true, status: 200, json: async () => ({ ids }), headers: new Headers() };
        };
        const queue = { current: () => ({ id: "img" }), itemAt: () => null };
        mod.registerKeys(makeScreen({ project: { id: "p1" }, flag: { show() {} }, queue }));
        const out = {};
        press("KeyM", "M", { shiftKey: true });
        await new Promise((done) => setTimeout(done, 20));
        out.flag = calls.splice(0);
        press("KeyM", "m");
        out.plainM = calls.splice(0);
        press("KeyT", "T", { shiftKey: true });
        out.note = calls.splice(0);
        press("KeyM", "M", { shiftKey: true, ctrlKey: true });
        out.withCtrl = calls.splice(0);
        return out;
        """,
    )
    assert found["flag"] == ["flag:/api/projects/p1/flags/add"]  # at once, no trip to the Info tab
    assert found["plainM"] == ["search:m"]
    assert found["note"] == ["notes"] and found["withCtrl"] == []


@needs_node
def test_c_confirms_only_while_checking_and_otherwise_starts_the_class_search():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const screen = makeScreen();
        mod.registerKeys(screen);
        press("KeyC", "c");
        const idle = calls.splice(0);
        screen.filter = { kind: CHECKING };
        press("KeyC", "c");
        await tick();
        const checking = calls.splice(0);
        press("KeyC", "c", { ctrlKey: true });
        return { idle, checking, copy: calls.splice(0) };
        """,
    )
    assert found == {"idle": ["search:c"], "checking": ["confirm"], "copy": []}


@needs_node
def test_the_label_keys_move_through_the_queue_and_zoom_and_pick_a_class():
    found = dom_run(
        MODULE,
        SETUP
        + """
        mod.registerKeys(makeScreen());
        press("ArrowRight", "ArrowRight");
        press("ArrowLeft", "ArrowLeft");
        press("Home", "Home");
        press("End", "End");
        press("Digit0", "0");
        press("Equal", "=");
        press("Minus", "-");
        press("Slash", "/");
        return calls;
        """,
    )
    assert found == ["move:1", "move:-1", "goTo:0", "goTo:Infinity", "fit", "zoom:1", "zoom:-1", "search:"]


@needs_node
def test_leaving_the_screen_frees_the_keys_and_the_keys_are_listed_with_what_they_do():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const controller = new AbortController();
        const where = { toggle: () => calls.push("where") };
        mod.registerKeys(makeScreen({ signal: controller.signal, where }));
        const rows = hotkeys.listHotkeys();
        const labels = rows.map((item) => item.label);
        const meanings = rows.map((item) => `${item.group}:${item.description}`);
        press("KeyM", "m");
        const withWhere = calls.splice(0);
        controller.abort();
        press("ArrowRight", "ArrowRight");
        return { labels, meanings, withWhere, after: calls.splice(0) };
        """,
    )
    assert {"Shift + M", "C", "Shift + T", "←", "→", "A–Z", "M"} <= set(found["labels"])
    assert {"Enter, A", "Ctrl / ⌘ + Shift + Z, Ctrl / ⌘ + Y"} <= set(found["labels"])  # one row per meaning
    assert len(found["meanings"]) == len(set(found["meanings"]))
    assert found["withWhere"] == ["where"] and found["after"] == []


@needs_node
def test_a_matches_whatever_the_suggestion_is_doing_and_never_opens_the_search():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const screen = makeScreen({ sayDontKnow: true });
        mod.registerKeys(screen);
        const prevented = press("KeyA", "a");
        const shifted = press("KeyA", "A", { shiftKey: true });
        return { calls, prevented, shifted };
        """,
    )
    assert found["prevented"] is True
    assert "search:a" not in found["calls"]
