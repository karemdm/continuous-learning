from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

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


def test_a_stroke_apart_from_the_selected_mask_is_a_new_object_unless_shift_joins_it():
    stroke = read_static("js", "components", "shapes", "brush-stroke.js")
    start = stroke.index("export function finish")
    finish = stroke[start : stroke.index("export function fillHolesOfTarget")]
    assert "done.how.join === true || bitsTouch(s.host.pixels(target), painted)" in finish
    assert 's.host.say("ui.brush.new_shape");' in finish and 'kind: "mask", class_id: done.classId' in finish
    pointer = read_static("js", "components", "shapes", "brush-pointer.js")
    assert "join: event.shiftKey" in pointer
    # Shift+click still draws a line from the last stamp; Shift+drag adds a piece without one
    assert "begin(s, mode, point, how)" in pointer and "lineTo(s, s.stroke.how.lineFrom);" in pointer


def test_the_row_of_a_mask_in_pieces_says_how_many():
    query = read_static("js", "components", "shapes", "polygon-query.js")
    assert 't("ui.shapes.size.pieces", { count: pieces, size })' in query and "pieces > 1" in query
