import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "brush-dom.js")
SHAPES = STATIC_DIR.joinpath("js", "components", "shapes")
STATE_URL = json.dumps(SHAPES.joinpath("brush-state.js").as_uri())
DOM_URL = json.dumps(SHAPES.joinpath("brush-dom.js").as_uri())
POINTER_URL = json.dumps(SHAPES.joinpath("brush-pointer.js").as_uri())
STORE_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "store.js").as_uri())

SETUP = """
globalThis.CSS = { escape: (text) => String(text) };
const ctx = new Proxy({}, {
  get: (target, key) => (key === "createImageData"
    ? (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) })
    : target[key] ?? (() => {})),
  set: (target, key, value) => { target[key] = value; return true; },
});
const log = { commits: [], says: [], huds: 0, draws: 0 };
const shapes = [];
const makeHost = (over = {}) => {
  const surface = document.createElement("div");
  surface.rect = { left: 0, top: 0, right: 200, bottom: 100, width: 200, height: 100 };
  const canvas = { width: 100, height: 100, style: {}, getContext: () => ctx };
  return {
    surface,
    layer: {
      grid: () => ({ width: 100, height: 100, scale: 1 }),
      stroke: canvas, element: canvas, tinted: () => ({}),
    },
    shapes: () => shapes,
    visible: () => shapes,
    selected: () => null,
    currentClass: () => ({ id: "c1", name: "cat", color: "#ff0000" }),
    classOf: (id) => ({ id, name: "cat", color: "#ff0000" }),
    digitOf: () => null,
    pixels: () => null,
    image: () => ({ width: 200, height: 100 }),
    scale: () => ({ width: 200, height: 100 }),
    toImage: (e) => [(e.clientX - surface.rect.left) / surface.rect.width,
      (e.clientY - surface.rect.top) / surface.rect.height],
    newId: () => "m1",
    commit: (list, kind, select) => log.commits.push({ list, kind, select }),
    alpha: () => 0.5,
    drawMasks: () => { log.draws += 1; },
    paintHud: () => { log.huds += 1; },
    say: (key) => log.says.push(key),
    offerConvert: () => log.says.push("convert"),
    coarse: () => false,
    ...over,
  };
};
const ev = (type, x, y, extra = {}) => {
  const event = Object.assign(new Event(type, { bubbles: true, cancelable: true }),
    { button: 0, clientX: x, clientY: y, pointerId: 1, pointerType: "mouse", isPrimary: true }, extra);
  if ("stamp" in extra) Object.defineProperty(event, "timeStamp", { value: extra.stamp });
  return event;
};
"""


BUILD = """
const host = makeHost();
const s = (await import(STATE)).createState(host);
const dom = await import(DOM);
dom.buildBrushDom(s);
dom.wireBrushOptions(s);
"""


def run(body: str) -> object:
    consts = f"const STATE = {STATE_URL}; const DOM = {DOM_URL}; const STORE = {STORE_URL};"
    return dom_run(MODULE, SETUP + consts + BUILD + body)


@needs_node
def test_building_puts_the_ring_the_leader_and_the_string_on_the_surface():
    found = run("""
    const names = s.surface.children.map((node) => node.className || node.localName);
    return [names, s.ring.hidden, s.leader.hidden, s.string.style.display, s.options.hidden];
    """)
    assert found == [["brush-string", "brush-leader", "brush-ring"], True, True, "none", True]


@needs_node
def test_the_option_strip_has_the_two_tools_and_one_button_for_each_preset():
    found = run("""
    return [
      s.options.querySelectorAll(".brush-mode").map((b) => b.dataset.tool),
      s.options.querySelectorAll(".brush-preset").map((b) => b.dataset.preset),
      s.brushButton.getAttribute("aria-pressed"), s.eraserButton.getAttribute("aria-pressed"),
      s.sizeSlider.getAttribute("max"), s.sizeField.getAttribute("max"),
    ];
    """)
    assert found == [["brush", "eraser"], ["S", "M", "L"], "true", "false", "1000", "300"]


@needs_node
def test_the_tool_buttons_choose_the_tool_and_show_the_strip():
    found = run("""
    s.eraserButton.click();
    const pressed = s.eraserButton.getAttribute("aria-pressed");
    const eraser = [s.tool, s.options.hidden, s.surface.dataset.tool, pressed];
    s.brushButton.click();
    return [eraser, [s.tool, s.brushButton.getAttribute("aria-pressed")], log.huds];
    """)
    assert found == [["eraser", False, "eraser", "true"], ["brush", "true"], 2]


@needs_node
def test_the_size_field_and_a_preset_change_the_size_and_keep_it():
    found = run("""
    s.sizeField.value = "50";
    s.sizeField.dispatchEvent(new Event("change", { bubbles: true }));
    const typed = [s.size, localStorage.getItem("cl_brush_size") ?? null];
    s.sizeField.value = "oops";
    s.sizeField.dispatchEvent(new Event("change", { bubbles: true }));
    const kept = s.size;
    s.presets.querySelector('[data-preset="L"]').click();
    return [typed[0], kept, s.size, s.sizeField.value];
    """)
    assert found == [50, 50, 64, "64"]


@needs_node
def test_the_smoothing_slider_and_the_finger_box_change_the_state():
    found = run("""
    s.smoothSlider.value = "8";
    s.smoothSlider.dispatchEvent(new Event("input", { bubbles: true }));
    s.fingerBox.checked = true;
    s.fingerBox.dispatchEvent(new Event("change", { bubbles: true }));
    const { readSetting } = await import(STORE);
    return [s.smooth, s.smoothValue.textContent, s.underFinger, readSetting("brush_smooth"),
      readSetting("brush_under_finger")];
    """)
    assert found == [8, "8", True, "8", "on"]


@needs_node
def test_fill_holes_without_a_selected_mask_says_there_is_no_target():
    found = run("""
    s.holesButton.click();
    return [log.says, log.commits.length];
    """)
    assert found == [["ui.brush.holes.no_target"], 0]
