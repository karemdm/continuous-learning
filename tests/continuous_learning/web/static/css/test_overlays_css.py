from tests.continuous_learning.web.page_helpers import read_static


def test_a_tag_inside_the_selected_suggestion_stays_above_it():
    # the selected box (z-index 2) hid the tag of a smaller box inside it
    css = read_static("css", "overlays.css")
    assert ".sg-box:not(.is-selected) > .sg-tag { z-index: 3; }" in css


def test_a_selected_suggestion_has_one_frame_its_dashed_line_with_handles():
    # a solid ring around the dashed line drew a second frame
    css = read_static("css", "overlays.css")
    assert ".sg-box.is-selected::after" not in css
    assert ".sg-box.is-selected .sg-dash" in css
