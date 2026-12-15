from tests.continuous_learning.web.page_helpers import read_static


def test_the_chosen_grid_segment_keeps_the_weight_of_the_others():
    """A bold chosen segment changed its width when the choice moved."""
    learn = read_static("css", "label-learn.css")
    chosen = learn[learn.index('.segmented > .review-segment[aria-checked="true"] {') :].split("}")[0]
    assert "font-weight: var(--weight-medium);" in chosen
    assert "box-shadow: inset 0 0 0 1px var(--brand);" in chosen
    size = read_static("css", "data.css")
    pressed = size[size.index('.size-control > button[aria-pressed="true"] {') :].split("}")[0]
    assert "font-weight: var(--weight-medium);" in pressed


def test_the_reason_learn_is_disabled_keeps_learn_at_the_top_right_of_label():
    """A long reason pushed Learn to the second row of the header (anomaly, with no Normal image)."""
    css = read_static("css", "label-learn.css")
    wide = css[css.index("@media (min-width: 768px) {\n  .label-learn .learn-host") :]
    assert ".label-learn .learn-host { flex-wrap: nowrap; }" in wide
    assert ".label-learn .learn-reason { order: -1; flex: 0 1 12rem;" in wide
    assert "text-overflow: ellipsis; white-space: nowrap;" in wide
    learn = read_static("js", "components", "learn-panel.js")
    assert "reason.title = reason.textContent = why || missing;" in learn  # whole in the tooltip
