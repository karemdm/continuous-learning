import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "mask-brush.js")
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
const make = document.createElement.bind(document);
document.createElement = (tag) => {
  const node = make(tag);
  if (tag === "canvas") node.getContext = () => ctx;
  return node;
};
const host = makeHost(HOST_OVER);
const brush = mod.createMaskBrush(host);
const fire = (type, x, y, extra) => host.surface.dispatchEvent(ev(type, x, y, extra));
"""


def run(body: str, host: str = "{}") -> object:
    return dom_run(MODULE, SETUP + f"const HOST_OVER = {host};" + BUILD + body)


@needs_node
def test_a_new_brush_is_on_select_with_its_texts_written_and_its_strip_hidden():
    found = run("""
    const strip = brush.options;
    return [brush.tool(), brush.active(), brush.painting(), brush.size(), strip.hidden,
      strip.getAttribute("aria-label"), brush.options.querySelector(".brush-field-name").textContent,
      host.surface.children.length];
    """)
    assert found == ["select", False, False, 24, True, "ui.brush.options", "ui.brush.size", 3]


@needs_node
def test_choosing_the_brush_shows_the_strip_and_a_drag_commits_one_mask_of_the_current_class():
    found = run("""
    brush.setTool("brush");
    fire("pointerdown", 40, 20);
    const during = [brush.painting(), brush.hidden()];
    fire("pointermove", 120, 40);
    fire("pointerup", 120, 40);
    const made = log.commits[0];
    return [brush.options.hidden, during, brush.painting(), log.commits.length, made.kind,
      made.list[0].class_id, made.list[0].source, made.select];
    """)
    assert found == [False, [True, None], False, 1, "mask", "c1", "human", "m1"]


@needs_node
def test_a_stroke_without_a_class_to_paint_with_does_not_start():
    found = run(
        """
        brush.setTool("brush");
        fire("pointerdown", 40, 20);
        return [brush.painting(), log.commits.length];
        """,
        "{ currentClass: () => null }",
    )
    assert found == [False, 0]


@needs_node
def test_the_eraser_on_a_selected_polygon_offers_the_conversion_instead_of_erasing():
    found = run(
        """
        brush.setTool("eraser");
        fire("pointerdown", 40, 20);
        return [brush.painting(), log.says, brush.hud(false).key];
        """,
        '{ selected: () => ({ kind: "polygon", id: "p1" }) }',
    )
    assert found == [False, ["convert"], "ui.brush.hud.eraser_polygon"]


@needs_node
def test_an_eraser_stroke_that_erases_nothing_says_why():
    stroke = """
        brush.setTool("eraser");
        fire("pointerdown", 40, 20);
        fire("pointermove", 120, 40);
        fire("pointerup", 120, 40);
        return [log.commits.length, log.says];
        """
    # no mask of the person under the stroke: with suggestions waiting, the way to fix one is said
    assert run(stroke) == [0, ["ui.brush.erase_nothing"]]
    assert run(stroke, "{ hasGuesses: () => true }") == [0, ["ui.brush.erase_suggestion"]]


@needs_node
def test_the_methods_the_editor_calls_resize_and_cancel_work_on_the_made_brush():
    found = run("""
    brush.setTool("brush");
    fire("pointerdown", 40, 20);
    const dropped = brush.cancel();
    const again = brush.cancel();
    brush.resize(true, false);
    brush.setFocus(true);
    brush.setZoom();
    return [dropped, again, brush.painting(), brush.size() > 24, log.commits.length];
    """)
    assert found == [True, False, False, True, 0]
