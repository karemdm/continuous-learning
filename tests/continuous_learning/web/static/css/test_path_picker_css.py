# ruff: noqa: E501 (lines of CSS)
from tests.continuous_learning.web.page_helpers import read_static


def test_the_picker_is_a_wide_window_whose_list_scrolls_inside():
    css = read_static("css", "path-picker.css")
    assert ".path-dialog[open] { display: flex; flex-direction: column; overflow: hidden; }" in css
    assert ".path-rows { flex: 1; min-block-size: 0;" in css and "overflow-y: auto; }" in css
    main = ".path-main { flex: 1; min-block-size: 0; display: grid; grid-template-columns: minmax(11rem, 14rem) 1fr; grid-template-rows: minmax(0, 1fr); }"
    assert main in css


def test_on_a_phone_the_places_are_one_row_the_time_column_goes_and_lines_are_tap_targets():
    css = read_static("css", "path-picker.css")
    phone = css[css.index("@media (max-width: 767px)") :]
    assert ".path-places { display: flex;" in phone and ".path-col-modified { display: none; }" in phone
    assert ".path-row, .path-crumb, .path-sort { min-block-size: 44px; }" in phone


def test_the_line_selected_and_the_place_shown_use_the_selection_colours():
    css = read_static("css", "path-picker.css")
    assert '.path-row[aria-selected="true"] { background: var(--selected-soft);' in css
    assert ".path-place[aria-current] { background: var(--selected-soft);" in css
