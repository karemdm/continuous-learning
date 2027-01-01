# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.page_helpers import needs_node, node_run

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "shapes", "mask-tools.js")
PIXELS_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "shapes", "mask-pixels.js").as_uri())


@needs_node
def test_merge_bits_joins_every_mask_and_gives_null_for_none():
    script = f"""
    const {{ bitsFrom, workSize }} = await import({PIXELS_URL});
    const grid = workSize(10, 10);
    const square = (x, y) => bitsFrom(new Uint8Array([1, 1, 1, 1]), {{ x, y, w: 2, h: 2 }}, grid);
    const joined = mod.mergeBits([square(0, 0), square(1, 1), square(6, 6)]);
    return [joined.count, [joined.x, joined.y, joined.w, joined.h], mod.mergeBits([])];
    """
    assert node_run(MODULE, script) == [11, [0, 0, 8, 8], None]


@needs_node
def test_split_bits_gives_each_piece_largest_first_and_keeps_corner_neighbours_together():
    script = f"""
    const {{ bitsFrom, workSize }} = await import({PIXELS_URL});
    const grid = workSize(10, 10);
    const values = new Uint8Array(100);
    for (const index of [0, 11, 22, 7, 8, 17, 18, 27, 28, 90]) {{ values[index] = 1; }}
    const bits = bitsFrom(values, {{ x: 0, y: 0, w: 10, h: 10 }}, grid);
    const parts = mod.splitBits(bits);
    const one = mod.splitBits(parts[0]);
    return [parts.map((part) => [part.count, part.x, part.y, part.w, part.h]), one.length === 1 && one[0] === parts[0]];
    """
    # the diagonal of three pixels is one piece (corners touch); the lone pixel is the smallest
    assert node_run(MODULE, script) == [[[6, 7, 0, 2, 3], [3, 0, 0, 3, 3], [1, 0, 9, 1, 1]], True]
