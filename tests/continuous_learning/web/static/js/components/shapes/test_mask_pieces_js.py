from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MAKE = (
    "const make = (x, y, rows) => { const w = rows[0].length; const h = rows.length;"
    " const packed = new Uint8Array(Math.ceil((w * h) / 8));"
    ' rows.join("").split("").forEach((c, i) => {'
    ' if (c === "1") { packed[i >> 3] |= 1 << (7 - (i & 7)); } });'
    " return { x, y, w, h, packed }; };"
)


@needs_node
def test_a_stroke_touches_a_mask_when_it_overlaps_or_lies_next_to_it():
    expression = (
        f"(() => {{ {MAKE} const mask = make(10, 10, ['11', '11']);"
        " return [bitsTouch(mask, make(11, 11, ['1'])), bitsTouch(mask, make(12, 12, ['1'])),"
        " bitsTouch(mask, make(13, 10, ['1'])), bitsTouch(mask, make(9, 13, ['10', '01'])),"
        " bitsTouch(mask, null)]; })()"
    )
    found = node_json(("components", "shapes", "mask-pieces.js"), "bitsTouch", expression)
    # overlapping, next to it at a corner: touching; a pixel apart or no stroke: not
    assert found == [True, True, False, False, False]


@needs_node
def test_a_mask_counts_its_separate_regions_with_corners_joining_them():
    expression = (
        f"(() => {{ {MAKE}"
        " return [pieceCount(make(0, 0, ['110', '110', '001'])),"
        " pieceCount(make(0, 0, ['1001', '0000', '1001'])),"
        " pieceCount(make(0, 0, ['1'])), pieceCount(null)]; })()"
    )
    found = node_json(("components", "shapes", "mask-pieces.js"), "pieceCount", expression)
    assert found == [1, 4, 1, 0]


STROKE = ("components", "shapes", "brush-stroke.js")

SETUP = """
const bits = (x, y, rows) => {
  const w = rows[0].length;
  const packed = new Uint8Array(Math.ceil((w * rows.length) / 8));
  const text = rows.join("");
  text.split("").forEach((c, i) => { if (c === "1") packed[i >> 3] |= 1 << (7 - (i & 7)); });
  const grid = { width: 10, height: 10, image: { width: 10, height: 10 } };
  return { x, y, w, h: rows.length, packed, grid, count: text.split("1").length - 1 };
};
const log = { says: [], commits: [] };
const target = { id: "t", kind: "mask", class_id: "c" };
const stroked = (cells, how) => {
  const buffer = new Uint8Array(100);
  cells.forEach(([x, y]) => { buffer[y * 10 + x] = 1; });
  const xs = cells.map((c) => c[0]);
  const ys = cells.map((c) => c[1]);
  const box = { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs) + 1,
    h: Math.max(...ys) - Math.min(...ys) + 1 };
  const canvas = { width: 10, height: 10, getContext: () => ({ clearRect() {} }) };
  const list = [target];
  return {
    buffer, layer: { grid: () => ({ width: 10, height: 10, scale: 1 }), stroke: canvas },
    host: {
      shapes: () => list, pixels: () => bits(0, 0, ["11", "11"]), selected: () => target,
      newId: () => "new", say: (key) => log.says.push(key), drawMasks() {},
      commit: (...args) => log.commits.push(args),
    },
    stroke: { mode: "brush", targets: [target], classId: "c", box, last: [8, 8], how },
  };
};
"""


@needs_node
def test_a_stroke_apart_from_the_selected_mask_is_a_new_object_unless_shift_joins_it():
    found = dom_run(
        STROKE,
        SETUP
        + """
        mod.finish(stroked([[8, 8], [8, 9]], { join: false }));
        mod.finish(stroked([[8, 8], [8, 9]], { join: true }));
        mod.finish(stroked([[2, 0], [2, 1]], { join: false }));
        const [apart, joined, touching] = log.commits.map(
                  ([list, kind, select]) => [list.length, kind, select]);
        return [apart, joined, touching, log.says];
        """,
    )
    assert found == [[2, "mask", "new"], [1, "paint", "t"], [1, "paint", "t"], ["ui.brush.new_shape"]]
