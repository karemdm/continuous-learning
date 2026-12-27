import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "brush-pointer.js")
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
    hasGuesses: () => false,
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
const host = makeHost(HOST_OVER);
const s = (await import(STATE)).createState(host);
(await import(DOM)).buildBrushDom(s);
mod.listenBrush(s);
const make = document.createElement.bind(document);
document.createElement = (tag) => {
  const node = make(tag);
  if (tag === "canvas") node.getContext = () => ctx;
  return node;
};
const fire = (type, x, y, extra) => {
  const event = ev(type, x, y, extra);
  s.surface.dispatchEvent(event);
  return event;
};
"""


def run(body: str, host: str = "{}") -> object:
    consts = f"const STATE = {STATE_URL}; const DOM = {DOM_URL}; const HOST_OVER = {host};"
    return dom_run(MODULE, SETUP + consts + BUILD + body)


@needs_node
def test_a_press_and_a_drag_with_the_brush_paint_one_new_mask_of_the_current_class():
    found = run("""
    s.tool = "brush";
    fire("pointerdown", 50, 25);
    const during = [s.stroke !== null, s.cursor, s.showRing, s.ring.hidden];
    fire("pointermove", 150, 25);
    fire("pointerup", 150, 25);
    const made = log.commits[0];
    return [during, log.commits.length, made.kind, made.list.length, made.list[0].class_id, made.select,
      s.stroke, s.lastStamp];
    """)
    assert found == [[True, [0.25, 0.25], True, False], 1, "mask", 1, "c1", "m1", None, [0.75, 0.25]]


@needs_node
def test_the_select_tool_leaves_the_pointer_alone():
    found = run("""
    const down = fire("pointerdown", 50, 25);
    fire("pointermove", 60, 25);
    fire("pointerup", 60, 25);
    return [s.stroke, log.commits.length, down.cancelBubble, s.ring.hidden];
    """)
    assert found == [None, 0, False, True]


@needs_node
def test_the_right_button_erases_even_with_the_brush_and_other_buttons_do_nothing():
    found = run("""
    s.tool = "brush";
    fire("pointerdown", 50, 25, { button: 2 });
    const right = s.stroke?.mode;
    fire("pointerup", 50, 25, { button: 2 });
    fire("pointerdown", 50, 25, { button: 1 });
    const middle = s.stroke;
    s.tool = "eraser";
    fire("pointerdown", 50, 25);
    return [right, middle, s.stroke.mode];
    """)
    assert found == ["eraser", None, "eraser"]


@needs_node
def test_moving_without_a_press_only_follows_the_ring_and_leaving_hides_it():
    found = run("""
    s.tool = "brush";
    fire("pointermove", 100, 50);
    const over = [s.cursor, s.ring.hidden, s.ring.style.left, s.ring.style.top, s.stroke];
    fire("pointerleave", 100, 50);
    const left = s.ring.hidden;
    fire("pointermove", 100, 50, { pointerType: "touch" });
    return [over, left, s.ring.hidden];
    """)
    assert found == [[[0.5, 0.5], False, "50%", "50%", None], True, True]


@needs_node
def test_a_second_finger_drops_the_stroke_and_a_pen_nearby_keeps_a_finger_from_painting():
    found = run("""
    s.tool = "brush";
    fire("pointerdown", 50, 25, { pointerType: "touch", stamp: 10000 });
    const one = s.stroke !== null;
    fire("pointerdown", 80, 25, { pointerType: "touch", pointerId: 2, isPrimary: false, stamp: 10010 });
    const two = [s.stroke, log.commits.length];
    fire("pointerup", 80, 25, { pointerType: "touch", pointerId: 2, isPrimary: false });
    fire("pointerup", 50, 25, { pointerType: "touch" });
    fire("pointermove", 50, 25, { pointerType: "pen", stamp: 20000 });
    fire("pointerdown", 50, 25, { pointerType: "touch", stamp: 20500 });
    const nearPen = s.stroke;
    fire("pointerup", 50, 25, { pointerType: "touch" });
    fire("pointerdown", 50, 25, { pointerType: "touch", stamp: 22000 });
    return [one, two, nearPen, s.stroke !== null, s.fingers.size];
    """)
    assert found == [True, [None, 0], None, True, 1]


@needs_node
def test_a_cancelled_pointer_throws_the_stroke_away_and_an_other_pointer_does_not_end_it():
    found = run("""
    s.tool = "brush";
    fire("pointerdown", 50, 25);
    fire("pointermove", 90, 25);
    fire("pointerup", 90, 25, { pointerId: 9 });
    const other = s.stroke !== null;
    fire("pointercancel", 90, 25);
    return [other, s.stroke, log.commits.length];
    """)
    assert found == [True, None, 0]


@needs_node
def test_alt_click_with_the_brush_fills_instead_of_painting_and_the_menu_is_closed_for_painting_tools():
    found = run("""
    s.tool = "brush";
    fire("pointerdown", 50, 25, { altKey: true });
    const filled = [s.stroke, log.says];
    const menu = fire("contextmenu", 50, 25).defaultPrevented;
    s.tool = "select";
    return [filled, menu, fire("contextmenu", 50, 25).defaultPrevented];
    """)
    assert found == [[None, ["ui.brush.no_outline"]], True, False]
