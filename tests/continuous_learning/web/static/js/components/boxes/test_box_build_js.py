from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-build.js")

SETUP = """
const quiet = () => new Proxy(function () {}, {
  get: (target, key) => (key === Symbol.toPrimitive ? () => 0 : key === "then" ? undefined : quiet()),
  apply: () => quiet(),
});
const nodes = new Map();
const find = (selector) => {
  if (!nodes.has(selector)) {
    const node = document.createElement("div");
    node.id = selector.replace("#", "");
    nodes.set(selector, node);
  }
  return nodes.get(selector);
};
let language = "en";
const make = () => new Proxy({
  say: (key) => `${language}:${key}`,
  q: find,
  shaped: false,
  project: { id: "p1", type: "detection" },
  canvas: { element: document.createElement("div"), zoom: () => 1 },
}, { get: (target, key) => (key in target ? target[key] : quiet()), set: (t, k, v) => (t[k] = v, true) });
"""


@needs_node
def test_the_image_area_is_an_application_described_by_its_keys_in_every_language():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        mod.buildStage(s);
        const area = s.canvas.element;
        const before = [area.getAttribute("role"), area.getAttribute("aria-describedby"),
          s.canvasKeys.id, area.getAttribute("aria-label"), s.canvasKeys.textContent];
        language = "pt";
        mod.paintLanguage(s);
        return [before, area.getAttribute("aria-label"), s.canvasKeys.textContent,
          find("#label-canvas").contains(s.canvasKeys)];
        """,
    )
    before, label, keys, inside = shown
    assert before == [
        "application",
        "label-canvas-keys",
        "label-canvas-keys",
        "en:ui.boxes.canvas",
        "en:ui.boxes.canvas_keys",
    ]
    assert (label, keys, inside) == ("pt:ui.boxes.canvas", "pt:ui.boxes.canvas_keys", True)


@needs_node
def test_a_language_switch_empties_the_live_line():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        mod.buildStage(s);
        find("#label-live").textContent = "a sentence of the other language";
        mod.paintLanguage(s);
        return find("#label-live").textContent;
        """,
    )
    assert shown == ""
