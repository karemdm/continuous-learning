from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "polygon-editor.js")

SETUP = """
globalThis.CSS = { escape: (v) => String(v) };
const noContext = new Proxy({}, { get: (target, key) => (key === "createImageData"
    ? (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }) : target[key] ?? (() => undefined)),
  set: (target, key, value) => { target[key] = value; return true; } });
Element.prototype.getContext = () => noContext;
const log = { commits: [], said: [], selects: [] };
const host = document.createElement("div");
const editor = mod.createPolygonEditor({
  host,
  onCommit: (list, kind) => log.commits.push({ list, kind }),
  onSelect: (id) => log.selects.push(id),
  onHover() {},
  announce: (text) => log.said.push(text),
  currentClass: () => ({ id: "c1", name: "cat", color: "#ff0000" }),
  classOf: (id) => ({ id, name: id, color: "#ff0000" }),
  digitOf: () => 1,
  maskUrl: () => null,
});
editor.setImage(100, 100);
const triangle = (id, extra = {}) => ({
  id, kind: "polygon", class_id: "c1", source: "human", bbox: [0.1, 0.1, 0.4, 0.4],
  points: [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]], holes: [], ...extra,
});
const click = (selector) => editor.options.querySelector(selector).click();
"""


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_the_editor_has_the_methods_of_the_box_editor_and_the_tools_of_shapes():
    found = run("""
    const names = ["setImage", "setBoxes", "boxes", "select", "selected", "setTool", "tool", "deleteSelected",
      "drawing", "closeDraft", "removeLastPoint", "setMode", "mode", "brush", "sam", "segmentImage",
      "maskPng", "readMask", "sizeText", "detailText", "hud", "options", "render"];
    return [names.filter((name) => !(name in editor)), editor.tool(), editor.mode()];
    """)
    assert found == [[], "select", "add"]


@needs_node
def test_only_a_polygon_that_came_from_a_mask_offers_the_simplify_slider_and_a_release_is_one_step():
    found = run("""
    const outline = [[[0.1, 0.1], [0.3, 0.101], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]];
    const slider = () => editor.options.querySelector(".poly-simplify");
    editor.setBoxes([triangle("a", { outline, points: outline[0] }), triangle("b")]);
    editor.select("b");
    const plain = slider().hidden;
    editor.select("a");
    const traced = slider().hidden;
    const input = slider().querySelector("input");
    input.value = "3";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    const typing = log.commits.length;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    return [plain, traced, typing, log.commits.map((c) => c.kind)];
    """)
    assert found == [True, False, 0, ["simplify"]]


@needs_node
def test_converting_a_polygon_to_a_mask_is_one_step_that_keeps_its_class_and_confirmed_becomes_corrected():
    found = run("""
    editor.setBoxes([triangle("a", { source: "confirmed", bbox: [0, 0, 0.9, 0.9],
      points: [[0, 0], [0.9, 0], [0.9, 0.9], [0, 0.9]] })]);
    editor.select("a");
    click(".poly-convert");
    const done = log.commits.at(-1);
    return [log.commits.length, done.kind, done.list[0].kind, done.list[0].class_id, done.list[0].source,
      done.list[0].id];
    """)
    assert found == [1, "convert", "mask", "c1", "corrected", "a"]


@needs_node
def test_a_cut_starts_only_on_a_polygon_and_says_so_before_any_point_is_drawn():
    found = run("""
    const surface = host.querySelector(".poly-surface") ?? host.firstElementChild;
    surface.rect = { left: 0, top: 0, right: 200, bottom: 200, width: 200, height: 200 };
    editor.setImage(200, 200);
    editor.setBoxes([triangle("a")]);
    editor.setTool("polygon");
    editor.setMode("cut");
    const tap = (x, y) => {
      for (const type of ["pointerdown", "pointerup"]) {
        surface.dispatchEvent(Object.assign(new Event(type, { bubbles: true, cancelable: true }),
          { button: 0, clientX: x, clientY: y, pointerId: 1, pointerType: "mouse", isPrimary: true }));
      }
    };
    tap(190, 190);
    const nothing = [editor.drawing(), editor.selected()?.id ?? null];
    tap(80, 40);
    return [nothing, editor.drawing(), editor.selected()?.id ?? null];
    """)
    assert found == [[False, None], True, "a"]
