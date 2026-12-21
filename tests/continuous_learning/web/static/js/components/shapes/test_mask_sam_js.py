from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "mask-sam.js")

SETUP = """
globalThis.CSS = { escape: (text) => String(text) };
const ctx = new Proxy({}, {
  get: (target, key) => (key === "createImageData"
    ? (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }) : target[key] ?? (() => {})),
  set: (target, key, value) => { target[key] = value; return true; },
});
Element.prototype.getContext = () => ctx;
const log = { prepares: [], next: [], region: 0, hud: 0 };
const makeHost = (over = {}) => ({
  surface: document.createElement("div"),
  frame: null,
  layer: { grid: () => ({ width: 100, height: 100 }), decode: async () => null, tinted: () => ({}) },
  service: {
    prepare: async (ids) => {
      log.prepares.push(ids);
      return { ready: Object.fromEntries(ids.map((id) => [id, true])) };
    },
    job: async () => jobOut({ state: "done" }), cancel: async () => {},
    decode: async () => ({ candidates: [] }),
    outline: async () => ({ polygons: [] }), consent: async () => false, engines: async () => [], close() {},
  },
  currentClass: () => ({ id: "c1", name: "cat", color: "#ff0000" }),
  classOf: (id) => ({ id, color: "#ff0000" }), coarse: () => false,
  hasRegion: () => false, useRegion: () => { log.region += 1; },
  say() {}, paintHud: () => { log.hud += 1; }, nextReady: (on) => log.next.push(on),
  picture: () => null, shapes: () => [], visible: () => [], pixels: () => null, newId: () => "m1",
  commit() {}, imageSize: () => ({ width: 100, height: 100 }),
  toImage: (e) => [e.clientX / 200, e.clientY / 100],
  ...over,
});
const settle = () => new Promise((done) => setTimeout(done, 0));
"""


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_click_to_segment_is_a_tool_that_stays_off_until_the_segment_tool_is_chosen():
    found = run("""
    const tool = mod.createMaskSam(makeHost());
    const names = ["options", "setTool", "active", "busy", "hud", "setImage", "accept", "discard",
      "removeLast",
      "walk", "escape", "cancel", "refresh", "close"];
    const before = [tool.active(), log.prepares.length];
    tool.setImage("i1", "i2");
    tool.setTool("segment");
    await settle();
    return [names.filter((name) => !(name in tool)), before, tool.active(), log.prepares.flat()];
    """)
    assert found[0] == [] and found[1] == [False, 0] and found[2] is True
    assert found[3][0] == "i1"  # the image on screen is encoded at once, the next one ahead


@needs_node
def test_the_screen_hears_that_the_next_image_is_ready_only_for_the_tool_on_screen_and_once_per_change():
    found = run("""
    const tool = mod.createMaskSam(makeHost());
    tool.setImage("i1", "i2");
    tool.setTool("segment");
    await settle();
    await settle();
    tool.refresh();
    tool.refresh();
    const during = [...log.next];
    tool.setTool("select");
    return [during, log.next];
    """)
    assert found[0] == [True] and found[1] == [True, False]


@needs_node
def test_the_hint_names_the_class_and_offers_the_negative_click_with_a_mouse_but_not_a_finger():
    found = run("""
    const mouse = mod.createMaskSam(makeHost());
    const finger = mod.createMaskSam(makeHost({ coarse: () => true }));
    return [mouse.hud().key, mouse.hud().params, Boolean(mouse.hud().count), Boolean(finger.hud().count)];
    """)
    assert found == ["ui.sam.hud.start", {"name": "cat"}, True, False]


@needs_node
def test_the_link_to_the_region_suggestion_shows_only_for_an_image_that_has_one():
    found = run("""
    const out = [];
    for (const has of [false, true]) {
      const tool = mod.createMaskSam(makeHost({ hasRegion: () => has }));
      tool.setTool("segment");
      tool.refresh();
      out.push(tool.options.querySelector(".sam-region")?.hidden ?? "missing");
    }
    return out;
    """)
    assert found == [True, False]
