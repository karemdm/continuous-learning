# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.page_helpers import needs_node, node_run

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "shapes", "mask-fill.js")
PIXELS_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "shapes", "mask-pixels.js").as_uri())


@needs_node
def test_holes_fill_and_alt_click_fills_only_inside_a_closed_outline():
    script = f"""
    const {{ bitsExtent, bitsFrom, combine, stampSegment, workSize }} = await import({PIXELS_URL});
    const {{ fillHoles, fillInside }} = mod;
    const grid = workSize(30, 30);
    const values = new Uint8Array(900);
    const sides = [[[5, 5], [20, 5]], [[20, 5], [20, 20]], [[20, 20], [5, 20]], [[5, 20], [5, 5]]];
    for (const [a, b] of sides) {{ stampSegment(values, grid, a, b, 1); }}
    const ring = bitsFrom(values, {{ x: 0, y: 0, w: 30, h: 30 }}, grid);
    const full = fillHoles(ring);
    const inside = fillInside(ring, 12, 12);
    const gap = new Set([4 * 30 + 12, 5 * 30 + 12, 6 * 30 + 12]);
    const open = bitsFrom(values.map((v, i) => (gap.has(i) ? 0 : v)), {{ x: 0, y: 0, w: 30, h: 30 }}, grid);
    const cut = combine(full, ring, "subtract");
    const joined = combine(ring, cut, "union");
    return [full.count > ring.count, inside.count === full.count, fillInside(ring, 5, 5),
      fillInside(ring, 25, 25), fillInside(open, 12, 12), fillHoles(cut) === cut,
      joined.count === full.count, combine(ring, ring, "subtract"), bitsExtent(full).area === full.count / 900,
      fillHoles(null), fillInside(null, 1, 1)];
    """
    shown = node_run(MODULE, script)
    assert shown == [True, True, None, None, None, True, True, None, True, None, None]
