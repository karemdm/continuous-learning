from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "shape-overlay.js")

SETUP = """
const calls = [];
const context = new Proxy({}, {
  get: (target, key) => (key in target ? target[key] : (...args) => calls.push([String(key), ...args])),
  set: (target, key, value) => { target[key] = value; calls.push(["set " + String(key),
    value]); return true; },
});
"""


@needs_node
def test_a_large_image_is_scaled_down_to_the_longest_side_keeping_its_ratio():
    code = """
    return [mod.overlaySize(3200, 1600), mod.overlaySize(800, 600), mod.overlaySize(0, 0)];
    """
    big, small, empty = dom_run(MODULE, code)
    assert big == {"width": 1600, "height": 800}
    assert small == {"width": 800, "height": 600}
    assert empty == {"width": 1, "height": 1}


@needs_node
def test_a_box_is_turned_from_relative_values_into_canvas_pixels():
    code = "return mod.boxRect([0.1, 0.2, 0.5, 0.25], { width: 200, height: 100 });"
    assert dom_run(MODULE, code) == {"x": 20, "y": 20, "width": 100, "height": 25}


@needs_node
def test_a_box_is_outlined_twice_a_halo_first_then_the_class_colour():
    code = (
        SETUP
        + """
        mod.drawBox(context, { bbox: [0, 0, 0.5, 0.5] }, "#ff0000", { width: 100, height: 100 });
        return calls;
        """
    )
    calls = dom_run(MODULE, code)
    strokes = [call for call in calls if call[0] == "strokeRect"]
    assert strokes == [["strokeRect", 0, 0, 50, 50]] * 2
    styles = [call[1] for call in calls if call[0] == "set strokeStyle"]
    assert styles[1] == "#ff0000" and styles[0] != styles[1]
    widths = [call[1] for call in calls if call[0] == "set lineWidth"]
    assert widths[0] > widths[1]


@needs_node
def test_a_label_box_is_solid_and_a_suggested_box_is_dashed_halo_included():
    code = (
        SETUP
        + """
        const size = { width: 100, height: 100 };
        mod.drawBox(context, { bbox: [0, 0, 0.5, 0.5] }, "#ff0000", size);
        const label = calls.splice(0);
        mod.drawBox(context, { bbox: [0, 0, 0.5, 0.5] }, "#ff0000", size, true);
        return [label, calls, mod.SUGGESTION_DASHES.likely];
        """
    )
    label, suggested, dash = dom_run(MODULE, code)
    assert ["setLineDash", []] in label and ["setLineDash", dash] not in label
    assert suggested.index(["setLineDash", dash]) < suggested.index(["strokeRect", 0, 0, 50, 50])


@needs_node
def test_a_suggested_polygon_keeps_its_fill_and_has_a_dashed_outline():
    code = (
        SETUP
        + """
        const shape = { points: [[0, 0], [1, 0], [1, 1]] };
        mod.drawPolygon(context, shape, "#00ff00", { width: 10, height: 10 }, true);
        return [calls, mod.SUGGESTION_DASHES.likely];
        """
    )
    calls, dash = dom_run(MODULE, code)
    names = [call[0] for call in calls]
    assert ["fill", "evenodd"] in calls and ["setLineDash", dash] in calls and names[-1] == "stroke"


@needs_node
def test_the_dash_of_a_suggestion_says_its_level_as_on_the_label_screen():
    code = (
        SETUP
        + """
        const size = { width: 100, height: 100 };
        const dashes = {};
        for (const level of ["likely", "uncertain", "dont_know"]) {
          calls.splice(0);
          mod.drawBox(context, { bbox: [0, 0, 0.5, 0.5] }, "#ff0000", size, level);
          dashes[level] = [calls.find((call) => call[0] === "setLineDash")[1],
            calls.find((call) => call[0] === "set lineCap")[1]];
        }
        return [dashes, mod.SUGGESTION_DASHES];
        """
    )
    dashes, table = dom_run(MODULE, code)
    assert {level: dash for level, (dash, _) in dashes.items()} == table
    assert len({tuple(dash) for dash in table.values()}) == 3
    assert dashes["dont_know"][1] == "round" and dashes["likely"][1] == "butt"


@needs_node
def test_a_polygon_is_traced_with_its_holes_and_filled_even_odd():
    code = (
        SETUP
        + """
        const shape = {
          points: [[0, 0], [1, 0], [1, 1]],
          holes: [[[0.2, 0.2], [0.4, 0.2], [0.4, 0.4]]],
        };
        mod.drawPolygon(context, shape, "#00ff00", { width: 10, height: 20 });
        return calls;
        """
    )
    calls = dom_run(MODULE, code)
    names = [call[0] for call in calls]
    assert names.count("moveTo") == 2 and names.count("closePath") == 2
    assert ["lineTo", 10, 20] in calls
    assert ["fill", "evenodd"] in calls and names[-1] == "stroke"


@needs_node
def test_a_mask_png_is_tinted_in_the_class_colour_where_its_pixels_are_set():
    code = """
    const pixels = { data: new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 0, 255]) };
    let written = null;
    const canvas = {
      getContext: () => ({
        drawImage() {},
        getImageData: () => pixels,
        putImageData: (data) => { written = Array.from(data.data); },
      }),
    };
    globalThis.Image = class {
      constructor() { this.handlers = {}; }
      addEventListener(type, fn) { this.handlers[type] = fn; }
      set src(value) { setTimeout(() => this.handlers.load(), 0); }
    };
    const original = document.createElement.bind(document);
    document.createElement = (tag) => (tag === "canvas" ? Object.assign(original(tag),
      canvas) : original(tag));
    const layer = await mod.tintedMask("/mask.png", "#0a141e", { width: 2, height: 1 });
    return [layer !== null, written];
    """
    ok, written = dom_run(MODULE, code)
    assert ok is True and written == [10, 20, 30, 89, 10, 20, 30, 0]


@needs_node
def test_a_mask_png_that_cannot_be_read_gives_no_layer():
    code = """
    globalThis.Image = class {
      constructor() { this.handlers = {}; }
      addEventListener(type, fn) { this.handlers[type] = fn; }
      set src(value) { setTimeout(() => this.handlers.error(), 0); }
    };
    return await mod.tintedMask("/missing.png", "#ffffff", { width: 2, height: 2 });
    """
    assert dom_run(MODULE, code) is None
