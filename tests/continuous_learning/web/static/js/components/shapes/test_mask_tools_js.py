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


@needs_node
def test_clean_bits_removes_small_holes_and_specks_and_always_keeps_the_largest_piece():
    script = f"""
    const {{ bitsFrom, workSize }} = await import({PIXELS_URL});
    const grid = workSize(20, 20);
    const values = new Uint8Array(400);
    for (let row = 2; row < 12; row += 1) {{ values.fill(1, row * 20 + 2, row * 20 + 12); }}
    values[5 * 20 + 5] = 0;  // a hole of one pixel
    for (const index of [8 * 20 + 8, 8 * 20 + 9, 9 * 20 + 8, 9 * 20 + 9]) {{ values[index] = 0; }}  // a hole of four
    values[15 * 20 + 15] = 1;  // a speck of one pixel
    for (const index of [17 * 20 + 2, 17 * 20 + 3, 18 * 20 + 2]) {{ values[index] = 1; }}  // a speck of three
    const bits = bitsFrom(values, {{ x: 0, y: 0, w: 20, h: 20 }}, grid);
    const small = mod.cleanBits(bits, 2);
    const large = mod.cleanBits(bits, 5);
    const lone = bitsFrom(new Uint8Array([1]), {{ x: 3, y: 3, w: 1, h: 1 }}, grid);
    return [
      [small.holes, small.specks, small.bits.count],
      [large.holes, large.specks, large.bits.count, [large.bits.x, large.bits.y, large.bits.w, large.bits.h]],
      mod.cleanBits(bits, 1).bits === bits, mod.cleanBits(lone, 100).bits === lone,
    ];
    """
    shown = node_run(MODULE, script)
    # under 2 pixels: the hole of one and the speck of one; under 5: every hole and speck, the square alone is left
    assert shown[0] == [1, 1, 95 + 1 + 3]
    assert shown[1] == [2, 2, 100, [2, 2, 10, 10]]
    assert shown[2:] == [True, True]


@needs_node
def test_clean_bits_never_counts_the_outside_of_a_ring_as_a_hole_and_fills_a_hole_left_by_a_speck():
    script = f"""
    const {{ bitsFrom, workSize }} = await import({PIXELS_URL});
    const grid = workSize(9, 9);
    const values = new Uint8Array(81).fill(1);
    for (const index of [30, 31, 32, 39, 41, 48, 49, 50]) {{ values[index] = 0; }}  // a hole of 8 around one pixel
    const bits = bitsFrom(values, {{ x: 0, y: 0, w: 9, h: 9 }}, grid);
    const ring = bitsFrom(values.map((on, at) => (at % 9 === 0 || at % 9 === 8 || at < 9 || at > 71 ? 1 : 0)), {{ x: 0, y: 0, w: 9, h: 9 }}, grid);
    const cleaned = mod.cleanBits(bits, 10);
    return [[cleaned.holes, cleaned.specks, cleaned.bits.count], mod.cleanBits(ring, 10).holes];
    """
    # the pixel inside the hole is a speck: it goes, then the whole hole of 9 is filled; the ring keeps its inside
    # of 49, too big; a box border is never a hole
    assert node_run(MODULE, script) == [[1, 1, 81], 0]
