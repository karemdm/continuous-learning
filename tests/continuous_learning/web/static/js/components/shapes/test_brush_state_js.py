import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "brush-state.js")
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


@needs_node
def test_a_fresh_state_starts_on_select_with_no_stroke_and_the_defaults_of_the_settings():
    script = (
        SETUP
        + """
    const host = makeHost();
    const s = mod.createState(host);
    return {
      tool: s.tool, size: s.size, smooth: s.smooth, finger: s.underFinger, stroke: s.stroke, pen: s.pen,
      cursor: s.cursor, last: s.lastStamp, ring: s.showRing, keys: s.byKeys, buffer: s.buffer.length,
      fingers: s.fingers.size, same: [s.host === host, s.surface === host.surface, s.layer === host.layer],
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "tool": "select",
        "size": 24,
        "smooth": 3,
        "finger": False,
        "stroke": None,
        "pen": False,
        "cursor": None,
        "last": None,
        "ring": False,
        "keys": False,
        "buffer": 0,
        "fingers": 0,
        "same": [True, True, True],
    }


@needs_node
def test_the_kept_settings_come_back_in_a_new_state():
    script = (
        SETUP
        + f"""
    const {{ writeSetting }} = await import({STORE_URL});
    writeSetting("brush_size", "40");
    writeSetting("brush_smooth", "7");
    writeSetting("brush_under_finger", "on");
    const s = mod.createState(makeHost());
    return [s.size, s.smooth, s.underFinger];
    """
    )
    assert dom_run(MODULE, script) == [40, 7, True]


@needs_node
def test_a_kept_size_or_smoothing_out_of_range_is_brought_back_into_it():
    script = (
        SETUP
        + f"""
    const {{ writeSetting }} = await import({STORE_URL});
    writeSetting("brush_size", "9999");
    writeSetting("brush_smooth", "-4");
    writeSetting("brush_under_finger", "maybe");
    const s = mod.createState(makeHost());
    return [s.size, s.smooth, s.underFinger];
    """
    )
    assert dom_run(MODULE, script) == [300, 0, False]


@needs_node
def test_two_states_do_not_share_their_collections():
    script = (
        SETUP
        + """
    const first = mod.createState(makeHost());
    const second = mod.createState(makeHost());
    first.fingers.add(7);
    first.tool = "brush";
    return [first.fingers.size, second.fingers.size, second.tool, first.buffer === second.buffer];
    """
    )
    assert dom_run(MODULE, script) == [1, 0, "select", False]
