# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "mask-actions.js")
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

SETUP = (
    URLS
    + """
const { createState } = await import(STATE_URL);
const dom = await import(DOM_URL);
const edit = await import(EDIT_URL);
const { bitsExtent, bitsFrom } = await import(PIXELS_URL);
const noContext = new Proxy({}, { get: () => () => undefined });
Element.prototype.getContext = () => noContext;
globalThis.CSS = { escape: (v) => String(v) };
const log = { commits: [], selects: [] };
const make = (shapes) => {
  const s = createState({
    host: document.createElement("div"),
    onCommit: (next, kind) => log.commits.push({ kind, shapes: next }),
    onSelect: (id, ids) => log.selects.push(ids),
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
const pick = (s, ids) => { s.group = new Set(ids); s.selectedId = ids.at(-1); };
const square = (id, x, extra = {}) => ({
  id, kind: "polygon", class_id: "c1", source: "human", bbox: [x, 0.1, 0.2, 0.2],
  points: [[x, 0.1], [x + 0.2, 0.1], [x + 0.2, 0.3], [x, 0.3]], holes: [], ...extra,
});
const maskOf = (id, grid, extra = {}) => {
  const bits = bitsFrom(new Uint8Array(100).fill(1), { x: 60, y: 60, w: 10, h: 10 }, grid);
  return { id, kind: "mask", class_id: "c1", source: "human", bits, ...bitsExtent(bits), ...extra };
};
"""
)


@needs_node
def test_merge_joins_the_selected_shapes_of_a_class_into_the_first_one_as_a_mask():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([]);
        s.shapes = [square("a", 0.1, { source: "accepted_batch" }), square("x", 0.5, { class_id: "c2" }), square("b", 0.2, { track: 3, interpolated: true }), maskOf("m", s.layer.grid())];
        pick(s, ["m", "a", "b"]);
        edit.refresh(s);
        const before = s.mergeButton.hidden;
        const merged = mod.mergeSelected(s);
        const [commit] = log.commits;
        const made = commit.shapes.find((shape) => shape.id === "a");
        return {
          before, merged, kind: commit.kind, ids: commit.shapes.map((shape) => shape.id),
          made: [made.kind, made.class_id, made.source, made.track ?? null, made.interpolated ?? null, made.bits.count],
          selected: [s.selectedId, s.group.size], after: s.mergeButton.hidden, hud: s.hudText.textContent,
        };
        """,
    )
    assert shown["before"] is False and shown["merged"] is True
    assert shown["kind"] == "merge"
    # the merged mask takes the place of the first in the list; the other class stays
    assert shown["ids"] == ["a", "x"]
    # two squares of 20 x 20 that overlap by half and a mask of 10 x 10 apart; a model's object becomes corrected
    assert shown["made"] == ["mask", "c1", "corrected", 3, None, 600 + 100]
    assert shown["selected"] == ["a", 1]
    assert shown["after"] is True
    assert shown["hud"] == "ui.shapes.merged"


@needs_node
def test_merge_refuses_one_shape_several_classes_and_a_mask_still_read():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([square("a", 0.1), square("x", 0.5, { class_id: "c2" }), { id: "m", kind: "mask", class_id: "c1", bbox: [0.6, 0.6, 0.1, 0.1] }]);
        s.layer.stored = () => undefined;
        const said = [];
        pick(s, ["a"]);
        said.push([mod.canMerge(s), mod.mergeSelected(s), s.hudText.textContent]);
        pick(s, ["a", "x"]);
        said.push([mod.canMerge(s), mod.mergeSelected(s), s.hudText.textContent]);
        pick(s, ["a", "m"]);
        said.push([mod.canMerge(s), mod.mergeSelected(s), s.hudText.textContent]);
        return { said, commits: log.commits.length };
        """,
    )
    assert shown["said"] == [
        [False, False, "ui.shapes.merge.few"],
        [False, False, "ui.shapes.merge.classes"],
        [True, False, "ui.brush.loading"],
    ]
    assert shown["commits"] == 0


@needs_node
def test_split_cuts_the_selected_mask_into_its_pieces_without_a_track():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([]);
        const values = new Uint8Array(100 * 100);
        for (let row = 0; row < 10; row += 1) { values.fill(1, row * 100, row * 100 + 10); values.fill(1, (50 + row) * 100 + 50, (50 + row) * 100 + 55); }
        const bits = bitsFrom(values, { x: 0, y: 0, w: 100, h: 100 }, s.layer.grid());
        s.shapes = [{ id: "o2", kind: "mask", class_id: "c1", source: "accepted_batch", track: 4, interpolated: true, bits, ...bitsExtent(bits) }, square("o5", 0.7)];
        s.taken = new Set(["o2", "o5"]);
        pick(s, ["o2"]);
        edit.refresh(s);
        const before = s.splitButton.hidden;
        const split = mod.splitSelected(s);
        const [commit] = log.commits;
        const again = mod.splitSelected(s);
        return {
          before, split, again, kind: commit.kind,
          parts: commit.shapes.map((shape) => [shape.id, shape.kind, shape.source, shape.track ?? null, shape.interpolated ?? null, shape.bits?.count ?? null]),
          selected: s.selectedId, after: s.splitButton.hidden, hud: s.hudText.textContent,
        };
        """,
    )
    assert shown["before"] is False and shown["split"] is True
    assert shown["kind"] == "split"
    assert shown["parts"] == [
        ["o2", "mask", "corrected", None, None, 100],
        ["o6", "mask", "corrected", None, None, 50],
        ["o5", "polygon", "human", None, None, None],
    ]
    assert shown["selected"] == "o2" and shown["after"] is True
    # a mask in one piece is not split again
    assert shown["again"] is False and shown["hud"] == "ui.shapes.split.none"


CLEAN = """
const s = make([]);
const grid = s.layer.grid();
const dotted = (x) => {
  const values = new Uint8Array(100 * 100);
  for (let row = 0; row < 10; row += 1) { values.fill(1, row * 100 + x, row * 100 + x + 10); }
  values[5 * 100 + x + 5] = 0;
  values[50 * 100 + x] = 1;
  return bitsFrom(values, { x: 0, y: 0, w: 100, h: 100 }, grid);
};
const one = dotted(0);
const two = dotted(40);
s.shapes = [
  { id: "m1", kind: "mask", class_id: "c1", source: "confirmed", track: 2, interpolated: true, bits: one, ...bitsExtent(one) },
  { id: "m2", kind: "mask", class_id: "c1", source: "human", bits: two, ...bitsExtent(two) },
  square("p", 0.7),
];
"""


@needs_node
def test_clean_plan_counts_the_selected_masks_or_every_mask_and_apply_is_one_change():
    shown = dom_run(
        MODULE,
        SETUP
        + CLEAN
        + """
        const all = mod.cleanPlan(s, 2);
        pick(s, ["m2", "p"]);
        const picked = mod.cleanPlan(s, 2);
        const none = mod.cleanPlan(s, 1);
        const targets = mod.cleanTargets(s);
        pick(s, ["p"]);
        const applied = mod.applyClean(s, all);
        const empty = mod.applyClean(s, none);
        const [commit] = log.commits;
        return {
          all: [all.holes, all.specks, [...all.changes.keys()], all.waiting],
          picked: [picked.holes, picked.specks, [...picked.changes.keys()]],
          none: none.changes.size, targets: [targets.masks.map((mask) => mask.id), targets.selected],
          applied, empty, commits: log.commits.length, kind: commit.kind,
          shapes: commit.shapes.map((shape) => [shape.id, shape.source, shape.track ?? null, shape.interpolated ?? null, shape.bits?.count ?? null]),
          selected: s.selectedId, hud: s.hudText.textContent,
        };
        """,
    )
    assert shown["all"] == [2, 2, ["m1", "m2"], False]
    assert shown["picked"] == [1, 1, ["m2"]]
    assert shown["none"] == 0
    assert shown["targets"] == [["m2"], True]
    assert shown["applied"] is True and shown["empty"] is False
    assert (shown["commits"], shown["kind"]) == (1, "clean")
    # each mask keeps its id and its track, takes the provenance of an edit and loses the mark
    assert shown["shapes"] == [
        ["m1", "corrected", 2, None, 100],
        ["m2", "human", None, None, 100],
        ["p", "human", None, None, None],
    ]
    assert shown["selected"] == "p" and shown["hud"] == "ui.shapes.cleaned"


@needs_node
def test_clean_plan_waits_for_a_mask_still_read_and_scales_the_size_to_the_grid():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([{ id: "m", kind: "mask", class_id: "c1", bbox: [0.6, 0.6, 0.1, 0.1] }]);
        s.layer.stored = () => undefined;
        const waiting = mod.cleanPlan(s, 50);
        s.layer.grid = () => ({ width: 50, height: 50, scale: 0.5, image: { width: 100, height: 100 } });
        const seen = [];
        s.layer.stored = (shape) => { seen.push(shape.id); return null; };
        mod.cleanPlan(s, 8);
        return [waiting.waiting, waiting.changes.size, seen];
        """,
    )
    assert shown == [True, 0, ["m"]]
