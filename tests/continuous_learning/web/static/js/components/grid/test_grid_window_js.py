from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_only_the_rows_on_screen_and_a_few_around_them_are_drawn():
    ranges = node_json(
        ("components", "grid", "grid-window.js"),
        "visibleRange",
        "[-10000, 300, -1000000].map((top) => visibleRange({ top, viewTop: 0, viewBottom: 800,"
        " rowHeight: 100, columns: 8, total: 20000 }))",
    )
    middle, top, end = ranges
    assert middle == {"firstRow": 97, "lastRow": 111, "rows": 2500, "from": 776, "to": 888}
    assert top["firstRow"] == 0 and top["to"] == 8 * 8  # five rows on screen and three spare below
    assert end["lastRow"] == end["rows"] == 2500 and end["to"] == 20000
    assert all(item["to"] - item["from"] <= 14 * 8 for item in ranges)


def test_the_grid_asks_for_pages_with_the_scope_as_repeated_keys_and_decorates_its_tiles():
    window = read_static("js", "components", "grid", "grid-window.js")
    assert "[value].flat().map((one) => [key, one])" in window
    assert "s.decorate?.(cell, image);" in window
    assert "offset=${page * PAGE_SIZE}&limit=${PAGE_SIZE}" in window
    # the empty rows above and below are padding of the list, so the scroll bar is the one of the whole list
    assert "s.list.style.paddingBlock = `${range.firstRow * size.rowHeight}px" in window
