import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "brush-api.js")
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
const api = mod.brushApi(s);
"""


def run(body: str, host: str = "{}") -> object:
    consts = f"const STATE = {STATE_URL}; const DOM = {DOM_URL}; const HOST_OVER = {host};"
    return dom_run(MODULE, SETUP + consts + BUILD + body)


@needs_node
def test_the_tool_chosen_tells_whether_the_brush_is_active():
    found = run("""
    const first = [api.tool(), api.active()];
    api.setTool("eraser");
    const eraser = [api.tool(), api.active(), api.options.hidden];
    api.setTool("select");
    return [first, eraser, [api.tool(), api.active(), api.options.hidden], api.options === s.options];
    """)
    assert found == [["select", False], ["eraser", True, False], ["select", False, True], True]


@needs_node
def test_the_hud_names_the_class_and_its_digit_and_follows_what_is_selected():
    over = "{ digitOf: () => 3, selected: () => globalThis.chosen ?? null }"
    found = run(
        """
        api.setTool("brush");
        const plain = api.hud(false);
        globalThis.chosen = { kind: "mask" };
        const extend = api.hud(false).key;
        api.setTool("eraser");
        const eraserMask = api.hud(false).key;
        globalThis.chosen = { kind: "polygon" };
        const eraserPolygon = api.hud(false).key;
        globalThis.chosen = null;
        return [plain.key, plain.params.name, extend, eraserMask, eraserPolygon, api.hud(false).key];
        """,
        over,
    )
    assert found == [
        "ui.brush.hud.brush",
        "cat (3)",
        "ui.brush.hud.extend",
        "ui.brush.hud.eraser_mask",
        "ui.brush.hud.eraser_polygon",
        "ui.brush.hud.eraser",
    ]


@needs_node
def test_a_selected_mask_is_named_with_its_number_in_the_shapes_list_by_the_brush_and_the_eraser():
    over = "{ digitOf: () => 1, selected: () => globalThis.chosen ?? null }"
    found = run(
        """
        shapes.push({ id: "m1", kind: "mask", class_id: "c1" }, { id: "m2", kind: "mask", class_id: "c1" });
        api.setTool("brush");
        globalThis.chosen = shapes[1];
        const brush = api.hud(false).params.name;
        api.setTool("eraser");
        return [brush, api.hud(false).params.name];
        """,
        over,
    )
    assert found == ["cat ui.boxes.shapes.number", "cat ui.boxes.shapes.number"]


@needs_node
def test_the_counter_adds_the_pen_state_when_focused_and_the_keys_of_the_tool_only_off_touch():
    found = run("""
    api.setTool("brush");
    const idle = api.hud(true).count;
    api.penToggle();
    const down = api.hud(true).count;
    const unfocused = api.hud(false).count;
    api.penToggle();
    const up = api.hud(true).count;
    api.setTool("eraser");
    const eraser = api.hud(false).count;
    return [idle.includes("alt_hint"), down.includes("pen_down"), unfocused.includes("pen_down"),
      up.includes("pen_up"), idle.includes("size_value"), eraser.includes("eraser_hint"),
      eraser.includes("alt_hint")];
    """)
    # the size is written next to its slider, never again in the counter
    assert found == [True, True, False, True, False, True, False]
    coarse = run(
        'api.setTool("eraser"); const e = api.hud(false).count; api.setTool("brush");'
        " return [e, api.hud(false).count];",
        "{ coarse: () => true }",
    )
    assert coarse == ["", ""]


@needs_node
def test_resizing_steps_the_size_in_the_wanted_direction_and_keeps_it():
    found = run("""
    const start = api.size();
    api.resize(true, false);
    const grown = api.size();
    api.resize(true, true);
    const big = api.size();
    api.resize(false, false);
    return [start, grown, big, api.size(), s.sizeValue.textContent === "ui.brush.size_value"];
    """)
    start, grown, big, shrunk, field = found
    assert start < grown < big
    assert big - grown > grown - start
    assert shrunk < big
    assert field is True


@needs_node
def test_the_keyboard_pen_stamps_and_the_arrows_move_the_ring_inside_the_image():
    found = run("""
    api.setTool("brush");
    api.penToggle();
    const down = [api.penDown(), api.painting(), s.cursor];
    api.penMove(20, 10);
    const moved = s.cursor;
    api.penMove(-9999, 9999);
    const clamped = s.cursor;
    api.penToggle();
    return [down, moved, clamped, api.penDown(), api.painting(), log.commits.length, log.commits[0].kind,
      log.says];
    """)
    # lowering the pen is said once; lifting it is said by the mask it makes
    held, moved, clamped, *rest = found
    assert [held, moved, clamped] == [[True, True, [0.5, 0.5]], [0.6, 0.6], [0, 1]]
    assert rest == [False, False, 1, "mask", ["ui.brush.pen_down"]]


@needs_node
def test_escape_lifts_the_pen_first_and_otherwise_drops_a_stroke_without_saving_it():
    found = run(f"""
    (await import({POINTER_URL})).listenBrush(s);
    api.setTool("brush");
    const nothing = api.escape();
    api.penToggle();
    const lifted = [api.escape(), api.penDown(), api.painting()];
    const saved = log.commits.length;
    s.surface.dispatchEvent(ev("pointerdown", 100, 50));
    const dragging = api.painting();
    const dropped = [api.escape(), api.painting(), log.commits.length];
    return [nothing, lifted, saved, dragging, dropped];
    """)
    assert found == [False, [True, False, False], 1, True, [True, False, 1]]


@needs_node
def test_hidden_gives_the_id_of_the_single_mask_being_painted_and_nothing_else():
    found = run("""
    const hidden = (stroke) => mod.brushApi({ stroke }).hidden();
    return [hidden({ single: true, targets: [{ id: "m7" }] }), hidden({ single: true, targets: [] }),
      hidden({ single: false, targets: [{ id: "m7" }] }), hidden(null)];
    """)
    assert found == ["m7", None, None, None]
