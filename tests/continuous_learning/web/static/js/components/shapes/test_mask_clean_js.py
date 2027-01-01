# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "mask-clean.js")
SHAPES_DIR = STATIC_DIR.joinpath("js", "components", "shapes")
URLS = "".join(
    f"const {name} = {json.dumps(SHAPES_DIR.joinpath(file).as_uri())};\n"
    for name, file in (
        ("STATE_URL", "polygon-state.js"),
        ("DOM_URL", "polygon-dom.js"),
        ("EDIT_URL", "polygon-edit.js"),
        ("PIXELS_URL", "mask-pixels.js"),
    )
)

PAGE = (
    URLS
    + """
const { createState } = await import(STATE_URL);
const dom = await import(DOM_URL);
const edit = await import(EDIT_URL);
const { bitsExtent, bitsFrom } = await import(PIXELS_URL);
const noContext = new Proxy({}, { get: () => () => undefined });
Element.prototype.getContext = () => noContext;
globalThis.CSS = { escape: (v) => String(v) };
const commits = [];
const make = (shapes) => {
  const s = createState({
    host: document.createElement("div"),
    onCommit: (next, kind) => commits.push({ kind, shapes: next }),
    onSelect: () => {},
    onHover: () => {},
    currentClass: () => ({ id: "c1", name: "cat", color: "#ff0000" }),
    classOf: (id) => ({ id, name: id, color: "#ff0000" }),
    digitOf: () => null,
    maskUrl: () => null,
  });
  dom.buildSurface(s);
  dom.buildHud(s);
  dom.buildPolygonOptions(s);
  dom.buildTools(s);
  dom.wireOptions(s);
  s.size = { width: 100, height: 100 };
  s.layer.setImage(100, 100);
  s.layer.render = () => {};  // no canvas pixels in Node
  s.shapes = shapes;
  edit.refresh(s);
  return s;
};
const maskOf = (s, id, speck) => {
  const values = new Uint8Array(100).fill(1);
  if (speck) {
    values.fill(0, 70);
    values[94] = 1;  // one pixel alone, two rows under the rest
  }
  const bits = bitsFrom(values, { x: 60, y: 60, w: 10, h: 10 }, s.layer.grid());
  return { id, kind: "mask", class_id: "c1", source: "human", bits, ...bitsExtent(bits) };
};
const dialog = () => document.querySelector("dialog");
const confirm = () => dialog().querySelector(".dialog-foot .btn-primary");
const status = () => dialog().querySelector(".clean-count").textContent;
const settle = () => new Promise((done) => setTimeout(done, 300));
"""
)


@needs_node
def test_open_clean_up_shows_the_count_before_apply_and_refuses_an_image_without_a_mask():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const empty = make([{ id: "p", kind: "polygon", class_id: "c1", bbox: [0.1, 0.1, 0.2, 0.2], points: [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3]], holes: [] }]);
        const none = mod.openCleanUp(empty);
        const refused = empty.message?.key;
        const s = make([]);
        s.shapes = [maskOf(s, "m", false)];
        const view = mod.openCleanUp(s);
        const counted = [status(), confirm().disabled, view.input.value, dialog().querySelector(".form p").textContent];
        view.input.value = "0";
        view.input.dispatchEvent(new Event("input"));
        await settle();
        const invalid = [status(), confirm().disabled];
        return { none, refused, counted, invalid, commits: commits.length };
        """,
    )
    assert shown["none"] is None
    assert shown["refused"] == "ui.shapes.clean.no_mask"
    # a mask with nothing to clean: the button waits
    assert shown["counted"] == ["ui.shapes.clean.nothing", True, "50", "ui.shapes.clean.scope_all"]
    assert shown["invalid"] == ["ui.shapes.clean.size_invalid", True]
    assert shown["commits"] == 0


@needs_node
def test_open_clean_up_counts_a_speck_and_apply_is_one_change():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = make([]);
        s.shapes = [maskOf(s, "m", true)];
        mod.openCleanUp(s);
        const counted = [status(), confirm().disabled];
        confirm().click();
        await settle();
        return { counted, kinds: commits.map((c) => c.kind), open: Boolean(dialog()?.open), count: commits[0]?.shapes[0].bits.count };
        """,
    )
    assert shown["counted"] == ["ui.shapes.clean.found", False]
    assert shown["kinds"] == ["clean"]
    assert shown["count"] == 70  # the lone pixel is gone, the rest stays
    assert not shown["open"]
