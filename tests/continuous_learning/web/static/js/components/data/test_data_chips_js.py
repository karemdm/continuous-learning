from tests.continuous_learning.web.page_helpers import read_static


def test_each_filter_in_use_is_a_chip_beside_the_filters_button():
    chips = read_static("js", "components", "data", "data-chips.js")
    for source in (
        "s.scope.task !== null",
        "filter.classIds ?? []",
        'filter.kind === "reference"',
        "s.tags.names.map(",
        "chipPressed(s, item)",
        "s.marks.issues",
    ):
        assert source in chips
    assert (
        "FILTER_SEGMENTS.has(filter.kind) && window.matchMedia(PHONE).matches" in chips
    )  # the segment only on a phone
    assert "paintActiveFilters(s);" in read_static("js", "components", "data", "data-paint.js")


def test_the_x_of_a_chip_takes_only_that_filter_away():
    chips = read_static("js", "components", "data", "data-chips.js")
    assert "(s.filter.classIds ?? []).filter((item) => item !== id)" in chips
    assert "s.tags.names.filter((item) => item !== name)" in chips
    assert "showScope(s, WHOLE, false)" in chips and "toggleChip(s, chip)" in chips
    assert 't("ui.filter.remove_class", { name: chip.text })' in chips
    assert 's.q("#filters-toggle").focus();' in chips


def test_the_chips_sit_in_the_search_row_and_scroll_inside_it_on_a_phone():
    css = read_static("css", "data.css")
    assert ".active-filters[hidden] { display: none; }" in css
    phone = css[css.index(".library-controls { order: 3;") :]
    assert ".active-filters { flex: 1 1 12rem; flex-wrap: nowrap; overflow-x: auto;" in phone
