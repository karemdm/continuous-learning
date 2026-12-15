from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_shapes_group


@needs_node
def test_the_pixels_of_a_suggestion_are_corrected_on_the_grid_and_sent_at_the_size_of_the_image():
    """Issue #808: the brush works on the grid of the suggestion; the answer has the size of the image."""
    expression = (
        "(() => {"
        " const grid = {width: 4, height: 2};"
        " const set = Uint8Array.from([1, 1, 0, 0, 1, 1, 0, 0]);"
        " const same = rescaleSet(set, grid, grid);"
        " const twice = rescaleSet(set, grid, {width: 8, height: 4});"
        " const painted = Uint8Array.from(set); painted[3] = 1;"
        " const history = [];"
        " for (let step = 0; step < STROKES_MAX + 5; step += 1) { remember(history, set); }"
        " return {same: Array.from(same), same_is_a_copy: same !== set, twice: Array.from(twice),"
        " any: [anySet(set), anySet(new Uint8Array(4))],"
        " differs: [differs(set, painted), differs(set, same), differs(set, new Uint8Array(2))],"
        " rgba: Array.from(rgbaOfSet(Uint8Array.from([1, 0]))), kept: history.length}; })()"
    )
    names = "rescaleSet, anySet, differs, rgbaOfSet, remember, STROKES_MAX"
    fixed = node_json(("components", "shapes", "mask-fix-pixels.js"), names, expression)
    assert fixed["same"] == [1, 1, 0, 0, 1, 1, 0, 0] and fixed["same_is_a_copy"] is True
    # a larger copy keeps the shape: the left half stays set, the right half stays unset
    assert len(fixed["twice"]) == 32
    assert fixed["twice"][:4] == [1, 1, 1, 1] and fixed["twice"][4:8] == [0, 0, 0, 0]
    assert fixed["any"] == [True, False] and fixed["differs"] == [True, False, True]
    assert fixed["rgba"] == [255, 255, 255, 255, 0, 0, 0, 255]  # white where set, black elsewhere, opaque
    assert fixed["kept"] == 30  # Ctrl+Z reaches back this many strokes
    # the brush paints with 1 and the eraser with 0 through the same function
    stamp = "stampSegment(%s, {width: 4, height: 2}, %s, %s, %s)"
    grid = node_json(
        ("components", "shapes", "mask-pixels.js"),
        "stampSegment",
        "(() => { const set = Uint8Array.from([1, 1, 0, 0, 1, 1, 0, 0]);"
        " const painted = Uint8Array.from(set); "
        + stamp
        % ("painted", "[3.5, 0.5]", "[3.5, 0.5]", "0.5")
        + ";"
        " const erased = Uint8Array.from(set); "
        + stamp
        % ("erased", "[0.5, 0.5]", "[1.5, 1.5]", "1, 0")
        + ";"
        " return [Array.from(painted), Array.from(erased)]; })()",
    )
    assert grid == [[1, 1, 0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]]


@needs_node
def test_a_crumb_of_a_suggestion_is_not_an_object_but_pixels_the_person_painted_are():
    """Issue #944: the guard of the browser says what the server says (``specks_of``)."""
    expression = (
        "(() => { const given = new Uint8Array(2000).fill(0); given.fill(1, 0, 1500);"
        " const crumb = new Uint8Array(2000); crumb.fill(1, 0, 1);"
        " const piece = new Uint8Array(2000); piece.fill(1, 0, 5);"
        " const painted = new Uint8Array(2000); painted[1999] = 1;"
        " return [onlyCrumb(crumb, given), onlyCrumb(piece, given), onlyCrumb(painted, given),"
        " onlyCrumb(new Uint8Array(2000), given), onlyCrumb(given, given)]; })()"
    )
    crumb, piece, painted, empty, whole = node_json(
        ("components", "shapes", "mask-fix-pixels.js"), "onlyCrumb", expression
    )
    assert (crumb, piece) == (True, False)  # 1 pixel of 2 000 is under a thousandth, 5 are over it
    assert (painted, empty, whole) == (
        False,
        False,
        False,
    )  # painted, nothing (its own message) and nothing erased
    review = read_shapes_group("review")
    assert "onlyCrumb(item.set, item.original)" in review and "ui.maskreview.fix.crumb" in review
