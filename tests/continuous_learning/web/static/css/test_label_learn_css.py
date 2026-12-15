from tests.continuous_learning.web.page_helpers import read_static


def test_the_chosen_grid_segment_keeps_the_weight_of_the_others():
    """A bold chosen segment changed its width when the choice moved (#1287)."""
    learn = read_static("css", "label-learn.css")
    chosen = learn[learn.index('.segmented > .review-segment[aria-checked="true"] {') :].split("}")[0]
    assert "font-weight: var(--weight-medium);" in chosen
    assert "box-shadow: inset 0 0 0 1px var(--brand);" in chosen
    size = read_static("css", "data.css")
    pressed = size[size.index('.size-control > button[aria-pressed="true"] {') :].split("}")[0]
    assert "font-weight: var(--weight-medium);" in pressed
