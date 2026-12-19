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


def test_the_sam_pill_shows_its_whole_sentence_and_keeps_cancel_on_one_line():
    css = read_static("css", "overlays.css")
    pill = css[css.index(".sam-pill {") :].split("}")[0]
    assert "inline-size: max-content;" in pill and "max-inline-size: calc(100% - 2 * var(--space-3));" in pill
    assert ".sam-pill-text { min-inline-size: 0; }" in css and "text-overflow: ellipsis" not in pill
    assert ".sam-pill > .btn { flex: none; white-space: nowrap; }" in css
