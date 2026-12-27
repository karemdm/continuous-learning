from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "brush-stroke.js")

SETUP = """
const bits = (rows) => {
  const w = rows[0].length;
  const packed = new Uint8Array(Math.ceil((w * rows.length) / 8));
  const text = rows.join("");
  text.split("").forEach((c, i) => { if (c === "1") packed[i >> 3] |= 1 << (7 - (i & 7)); });
  const grid = { width: w, height: rows.length, image: { width: w, height: rows.length } };
  return { x: 0, y: 0, w, h: rows.length, packed, grid, count: text.split("1").length - 1 };
};
const log = { says: [], commits: [] };
const state = (selected, pixels) => ({
  buffer: new Uint8Array(0),
  layer: { grid: () => ({ width: 4, height: 4, scale: 1 }) },
  host: {
    selected: () => selected, pixels: () => pixels, shapes: () => (selected ? [selected] : []),
    visible: () => (selected ? [selected] : []), classOf: () => ({ id: "c", color: "#ff0000" }),
    currentClass: () => ({ id: "c" }), offerConvert: () => log.says.push("convert"), hasGuesses: () => false,
    say: (key) => log.says.push(key), commit: (...args) => log.commits.push(args),
  },
});
"""


@needs_node
def test_the_eraser_on_a_selected_polygon_offers_to_convert_it():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const s = state({ id: "p", kind: "polygon" }, null);
        const started = mod.begin(s, "eraser", [0.5, 0.5], {});
        return [started, log.says, s.stroke ?? null];
        """,
    )
    assert found == [False, ["convert"], None]


@needs_node
def test_fill_holes_is_one_change_of_the_history():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const ring = bits(["1111", "1001", "1001", "1111"]);
        const mask = { id: "m", kind: "mask", class_id: "c" };
        const s = state(mask, ring);
        mod.fillHolesOfTarget(s);
        const done = log.commits.map(([list, kind, select]) => [list.length, kind, select,
          list[0].bits.count]);
        const none = state(null, null);
        log.says.length = 0;
        mod.fillHolesOfTarget(none);
        return [done, log.says];
        """,
    )
    assert found == [[[1, "fill", "m", 16]], ["ui.brush.holes.no_target"]]
