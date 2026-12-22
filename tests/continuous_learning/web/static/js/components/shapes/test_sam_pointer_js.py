import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "sam-pointer.js")
SHAPES = STATIC_DIR.joinpath("js", "components", "shapes")
URLS = {
    name: SHAPES.joinpath(f"sam-{name}.js").as_uri()
    for name in ("state", "dom", "job", "paint", "keep", "api", "pointer")
}
URLS["store"] = STATIC_DIR.joinpath("js", "shell", "store.js").as_uri()
SETUP = (
    "const URLS = "
    + json.dumps(URLS)
    + ";\n"
    + r"""
globalThis.CSS = { escape: (text) => String(text) };
const ctx = new Proxy({}, {
  get: (target, key) => (key === "createImageData"
    ? (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) })
    : target[key] ?? (() => {})),
  set: (target, key, value) => { target[key] = value; return true; },
});
Element.prototype.getContext = () => ctx;
const log = { say: [], commits: [], huds: 0, next: [], prepares: [], decodes: [], cancels: [], outlines: [],
  puts: [], timers: [], cleared: [], region: 0, closes: 0 };
ctx.putImageData = (picture, x, y) => log.puts.push({ data: [...picture.data], x, y });
const realTimeout = globalThis.setTimeout;
globalThis.setTimeout = (fn, ms) => { log.timers.push({ fn, ms }); return log.timers.length; };
globalThis.clearTimeout = (id) => log.cleared.push(id);
const settle = () => new Promise((done) => realTimeout(done, 0));
const SQUARE = { points: [[0, 0], [0.5, 0.001], [1, 0], [1, 1], [0, 1]], holes: [] };
const bitsOf = (x, y, w, h) => ({ x, y, w, h, count: w * h,
  packed: new Uint8Array(Math.ceil((w * h) / 8)).fill(255), grid: { width: 100, height: 100 } });
const makeService = (over = {}) => ({
  prepare: async (ids, consent, engine) => {
    log.prepares.push({ ids, consent, engine });
    return { ready: Object.fromEntries(ids.map((id) => [id, true])), encode_seconds: 3 };
  },
  job: async () => jobOut({ state: "done" }),
  cancel: async (id) => { log.cancels.push(id); },
  decode: async (body) => {
    log.decodes.push(body);
    return { candidates: [{ area: 0.1, png: "AA" }], best: 0 };
  },
  outline: async (body) => { log.outlines.push(body); return { polygons: [SQUARE] }; },
  consent: async () => false,
  engines: async () => [],
  close: () => { log.closes += 1; },
  ...over,
});
const makeHost = (over = {}) => ({
  surface: document.createElement("div"),
  layer: {
    grid: () => ({ width: 100, height: 100 }),
    decode: async (url) => (url.endsWith("BAD") ? null : bitsOf(0, 0, 10, 10)),
    tinted: () => ({}),
  },
  service: makeService(),
  currentClass: () => ({ id: "c1", name: "cat", color: "#ff0000" }),
  classOf: (id) => ({ id, color: "#ff0000" }),
  coarse: () => false,
  hasRegion: () => false,
  useRegion: () => { log.region += 1; },
  say: (key) => log.say.push(key),
  paintHud: () => { log.huds += 1; },
  nextReady: (on) => log.next.push(on),
  picture: () => null,
  shapes: () => [],
  newId: () => "m1",
  commit: (list, kind, select) => log.commits.push({ list, kind, select }),
  imageSize: () => ({ width: 100, height: 100 }),
  toImage: (e) => [e.clientX / 200, e.clientY / 100],
  ...over,
});
const build = async (over = {}, tool = "segment") => {
  const { createState } = await import(URLS.state);
  const { buildSamDom } = await import(URLS.dom);
  const s = createState(makeHost(over));
  buildSamDom(s);
  s.tool = tool;
  return s;
};
const ready = (s, id = "i1") => { s.imageId = id; s.ready.add(id); s.status = "ready"; return s; };
const ev = (type, x, y, extra = {}) => Object.assign(new Event(type, { bubbles: true, cancelable: true }),
  { button: 0, clientX: x, clientY: y, pointerId: 1, ...extra });
"""
)


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_the_context_menu_is_closed_on_the_surface_only_while_the_tool_is_active():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    const open = s.surface.dispatchEvent(ev("contextmenu", 10, 10));
    s.tool = "select";
    const other = s.surface.dispatchEvent(ev("contextmenu", 10, 10));
    return [open, other];
    """)
    assert found == [False, True]


@needs_node
def test_a_click_adds_a_positive_point_at_the_relative_position_and_decodes_it():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    const down = ev("pointerdown", 100, 50);
    s.surface.dispatchEvent(down);
    const held = [s.gesture.positive, down.defaultPrevented];
    s.surface.dispatchEvent(ev("pointerup", 100, 50));
    await settle();
    return [held, s.points, s.gesture, log.decodes.length, s.markers.children.length];
    """)
    assert found == [[True, True], [{"point": [0.5, 0.5], "positive": True}], None, 1, 1]


@needs_node
def test_a_press_moves_the_focus_to_the_canvas_so_enter_accepts_the_candidate():
    found = run("""
    const focused = [];
    const frame = document.createElement("div");
    frame.focus = (options) => focused.push(options);
    const s = ready(await build({ frame }));
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 100, 50));
    s.surface.dispatchEvent(ev("pointerup", 100, 50));
    return focused;
    """)
    assert found == [{"preventScroll": True}]


@needs_node
def test_the_right_button_the_alt_key_and_the_sign_button_add_a_negative_point():
    found = run("""
    const out = [];
    for (const [extra, negative] of [[{ button: 2 }, false], [{ altKey: true }, false], [{}, true]]) {
      const s = ready(await build());
      s.negative = negative;
      mod.listenSam(s);
      s.surface.dispatchEvent(ev("pointerdown", 20, 10, extra));
      s.surface.dispatchEvent(ev("pointerup", 20, 10, extra));
      out.push(s.points.map((item) => item.positive));
    }
    return out;
    """)
    assert found == [[False], [False], [False]]


@needs_node
def test_a_press_with_another_button_or_while_the_tool_is_not_active_starts_nothing():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 10, 10, { button: 1 }));
    const middle = s.gesture;
    s.tool = "select";
    const down = ev("pointerdown", 10, 10);
    s.surface.dispatchEvent(down);
    return [middle, s.gesture, down.defaultPrevented];
    """)
    assert found == [None, None, False]


@needs_node
def test_a_drag_draws_a_box_that_follows_the_pointer_and_becomes_a_box_prompt():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 40, 20));
    s.surface.dispatchEvent(ev("pointermove", 42, 21));
    const small = [s.gesture.box, s.boxMark.hidden];
    s.surface.dispatchEvent(ev("pointermove", 120, 60));
    const dragging = [s.gesture.box, s.boxMark.hidden, s.boxMark.style.width];
    s.surface.dispatchEvent(ev("pointerup", 120, 60));
    await settle();
    return [small, dragging, s.box, s.points, s.gesture, log.decodes[0].box];
    """)
    assert found == [
        [None, True],
        [[0.2, 0.2, 0.6, 0.6], False, "40%"],
        [0.2, 0.2, 0.6, 0.6],
        [],
        None,
        [0.2, 0.2, 0.6, 0.6],
    ]


@needs_node
def test_a_drag_from_the_far_corner_gives_the_same_box_with_the_smaller_corner_first():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 120, 60));
    s.surface.dispatchEvent(ev("pointermove", 40, 20));
    s.surface.dispatchEvent(ev("pointerup", 40, 20));
    return s.box;
    """)
    assert found == [0.2, 0.2, 0.6, 0.6]


@needs_node
def test_a_drag_with_no_width_or_height_adds_no_box():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 40, 20));
    s.surface.dispatchEvent(ev("pointermove", 40, 50));
    s.surface.dispatchEvent(ev("pointerup", 40, 50));
    return [s.box, s.points, s.gesture, s.boxMark.hidden, log.decodes.length];
    """)
    assert found == [None, [], None, True, 0]


@needs_node
def test_a_tap_with_a_finger_adds_a_point_and_a_drag_draws_the_box():
    found = run("""
    const s = ready(await build({ coarse: () => true }));
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 100, 50));
    s.surface.dispatchEvent(ev("pointerup", 100, 50));
    const tap = [s.points.length, s.box];
    s.surface.dispatchEvent(ev("pointerdown", 20, 10));
    s.surface.dispatchEvent(ev("pointermove", 100, 50));
    s.surface.dispatchEvent(ev("pointerup", 100, 50));
    return [tap, s.box];
    """)
    assert found == [[1, None], [0.1, 0.1, 0.5, 0.5]]


@needs_node
def test_a_click_outside_the_image_adds_no_point():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    for (const [x, y] of [[-10, 10], [250, 10], [10, -5], [10, 120]]) {
      s.surface.dispatchEvent(ev("pointerdown", x, y));
      s.surface.dispatchEvent(ev("pointerup", x, y));
    }
    return [s.points.length, s.gesture];
    """)
    assert found == [0, None]


@needs_node
def test_a_pointer_that_did_not_start_the_gesture_does_not_move_or_release_it():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 40, 20, { pointerId: 1 }));
    s.surface.dispatchEvent(ev("pointermove", 120, 60, { pointerId: 2 }));
    s.surface.dispatchEvent(ev("pointerup", 120, 60, { pointerId: 2 }));
    return [s.gesture.box, s.gesture.id, s.points.length, s.box];
    """)
    assert found == [None, 1, 0, None]


@needs_node
def test_moving_or_releasing_without_a_press_does_nothing():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointermove", 120, 60));
    s.surface.dispatchEvent(ev("pointerup", 120, 60));
    return [s.points.length, s.box, s.gesture, log.decodes.length];
    """)
    assert found == [0, None, None, 0]


@needs_node
def test_pressing_a_marker_removes_that_point_and_decodes_the_rest():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    for (const [x, y] of [[20, 10], [100, 50], [180, 90]]) {
      s.surface.dispatchEvent(ev("pointerdown", x, y));
      s.surface.dispatchEvent(ev("pointerup", x, y));
    }
    await settle();
    const down = ev("pointerdown", 0, 0);
    s.markers.children[1].dispatchEvent(down);
    await settle();
    return [s.points.map((item) => item.point), s.markers.children.length, s.gesture,
      down.defaultPrevented, log.decodes.at(-1).points.length];
    """)
    assert found == [[[0.1, 0.1], [0.9, 0.9]], 2, None, True, 2]


@needs_node
def test_cancelling_the_pointer_drops_the_gesture_and_the_box_being_drawn():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 40, 20));
    s.surface.dispatchEvent(ev("pointermove", 120, 60));
    const drawing = s.boxMark.hidden;
    s.surface.dispatchEvent(ev("pointercancel", 120, 60));
    s.surface.dispatchEvent(ev("pointercancel", 120, 60));
    return [drawing, s.gesture, s.boxMark.hidden, s.box, s.points.length];
    """)
    assert found == [False, None, True, None, 0]


@needs_node
def test_a_click_on_an_idle_image_asks_the_server_to_prepare_it():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 100, 50));
    s.surface.dispatchEvent(ev("pointerup", 100, 50));
    await settle();
    return [log.prepares.map((call) => call.ids), s.points.length, s.status];
    """)
    assert found == [[["i1"]], 1, "ready"]


@needs_node
def test_the_point_just_placed_gets_its_remove_hint_back_once_the_pointer_leaves_it():
    found = run("""
    const s = ready(await build());
    mod.listenSam(s);
    s.surface.dispatchEvent(ev("pointerdown", 100, 50));
    s.surface.dispatchEvent(ev("pointerup", 100, 50));
    await settle();
    const placed = [s.fresh, s.markers.children[0].title];
    const marker = s.markers.children[0];
    const out = (to) => Object.assign(new Event("pointerout", { bubbles: true }), { relatedTarget: to });
    marker.children[0].dispatchEvent(out(marker));
    const inside = s.fresh;
    marker.dispatchEvent(out(s.surface));
    return [placed, inside, s.fresh, s.markers.children[0].title];
    """)
    assert found == [[True, ""], True, False, "ui.sam.marker.remove"]
