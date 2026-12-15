from tests.continuous_learning.web.page_helpers import MASK_NAMES, needs_node, node_json


@needs_node
def test_a_painted_mask_is_saved_pixel_for_pixel_as_it_is_shown():
    expression = (
        "(() => { const grid = workSize(40, 30); const values = new Uint8Array(grid.width * grid.height);"
        " const box = stampSegment(values, grid, [10, 10], [25, 12], 3);"
        " const bits = bitsFrom(values, {x: 0, y: 0, w: grid.width, h: grid.height}, grid);"
        " const full = fullResolution(bits);"
        " const small = workSize(40, 30, 300); const few = new Uint8Array(small.width * small.height);"
        " stampSegment(few, small, [5, 5], [12, 6], 2);"
        " const half = bitsFrom(few, {x: 0, y: 0, w: small.width, h: small.height}, small);"
        " const big = fullResolution(half);"
        " const near = (i) => few[Math.floor(Math.floor(i / 40) / 2) * 20 + Math.floor((i % 40) / 2)];"
        " return [grid.scale, box !== null, bits.count > 0, full.every((v, i) => v === values[i]),"
        " [small.width, small.height], big.reduce((a, b) => a + b, 0) === 4 * half.count,"
        " big.every((v, i) => v === near(i)), bitsHas(bits, 10, 10), bitsHas(bits, 39, 29),"
        " JSON.stringify(bits) === JSON.stringify(bits.key)]; })()"
    )
    shown = node_json(("components", "shapes", "mask-pixels.js"), MASK_NAMES, expression)
    # the PNG of a save is the grid at the size of the image:
    # equal on a full grid, nearest-neighbour on a reduced one
    assert shown == [1, True, True, True, [20, 15], True, True, True, False, True]


@needs_node
def test_holes_fill_and_alt_click_fills_only_inside_a_closed_outline():
    expression = (
        "(() => { const grid = workSize(30, 30); const values = new Uint8Array(900);"
        " const sides = [[[5, 5], [20, 5]], [[20, 5], [20, 20]], [[20, 20], [5, 20]], [[5, 20], [5, 5]]];"
        " for (const [a, b] of sides) { stampSegment(values, grid, a, b, 1); }"
        " const ring = bitsFrom(values, {x: 0, y: 0, w: 30, h: 30}, grid);"
        " const full = fillHoles(ring); const inside = fillInside(ring, 12, 12);"
        " const gap = new Set([4 * 30 + 12, 5 * 30 + 12, 6 * 30 + 12]);"
        " const open = bitsFrom(values.map((v, i) => (gap.has(i) ? 0 : v)), {x: 0, y: 0, w: 30, h: 30},"
        " grid);"
        " const cut = combine(full, ring, 'subtract'); const joined = combine(ring, cut, 'union');"
        " return [full.count > ring.count, inside.count === full.count, fillInside(ring, 5, 5),"
        " fillInside(ring, 25, 25), fillInside(open, 12, 12), fillHoles(cut) === cut,"
        " joined.count === full.count, combine(ring, ring, 'subtract'),"
        " bitsExtent(full).area === full.count / 900]; })()"
    )
    shown = node_json(("components", "shapes", "mask-pixels.js"), MASK_NAMES, expression)
    assert shown == [True, True, None, None, None, True, True, None, True]


@needs_node
def test_a_save_sends_the_pixels_of_a_mask_only_when_they_changed():
    expression = (
        "(() => { const grid = workSize(4, 4); const whole = {x: 0, y: 0, w: 4, h: 4};"
        " const a = bitsFrom(new Uint8Array(16).fill(1), whole, grid);"
        " const b = bitsFrom(new Uint8Array(16).fill(1), whole, grid);"
        " return [maskChanged({bits: a}, null), maskChanged({bits: a}, {bits: a}),"
        " maskChanged({bits: b}, {bits: a}), maskChanged({png: 'x.png'}, {png: 'x.png'}),"
        " maskChanged({png: 'x.png'}, {png: 'x.png', bits: a}),"
        " maskChanged({png: 'y.png'}, {png: 'x.png'})]; })()"
    )
    shown = node_json(("components", "shapes", "mask-pixels.js"), MASK_NAMES, expression)
    # an undo back to the stored mask sends the stored pixels again: the server has the painted ones
    assert shown == [True, False, True, False, True, True]


@needs_node
def test_the_brush_size_steps_presets_and_ring_follow_the_design():
    expression = (
        "[stepSize(24, true, false), stepSize(24, true, true), stepSize(24, false, false),"
        " stepSize(300, true, true), stepSize(1, false, false), stepSize(2, true, false),"
        " clampSize(1, 1), clampSize(500, 1), clampSize(300, 2),"
        " sizeOfSlider(0), sizeOfSlider(1000), sizeOfSlider(sliderOfSize(24)),"
        " presetSize('M', 2), presetSize('L', 0.1),"
        " smoothPoint([0, 0], [10, 0], 0), smoothPoint([0, 0], [10, 0], 2),"
        " ringOffset(30, 0, 56), ringOffset(200, 0, 56)]"
    )
    shown = node_json(("components", "shapes", "mask-pixels.js"), MASK_NAMES, expression)
    assert shown == [28, 36, 21, 300, 1, 3, 4, 300, 200, 1, 300, 24, 16, 300, [10, 0], [5, 0], 56, -56]
