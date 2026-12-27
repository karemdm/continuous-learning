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


def test_boxes_shapes_and_suggestions_share_one_flush_square_tag_of_12_px_on_16_px():
    css = read_static("css", "overlays.css")
    tag = css[css.index("\n.box-chip {") :].split("}")[0]
    assert "block-size: var(--tag-h);" in tag and "padding: 0 4px;" in tag and "border-radius" not in tag
    assert "font: var(--weight-strong) var(--tag-size) / 1 var(--font);" in tag
    assert ".box-chip, .sg-tag {" in css and "margin-block-end: calc(var(--k) * var(--edge));" in css
    assert ".sg-tag > .suggest-chip { block-size: var(--tag-h);" in css
    hidden = ":is(.box-shape, .poly-anchor):not(.is-selected):not(.is-hovered) > .box-chip"
    assert hidden + " :is(.box-chip-number, .box-chip-source)" in css
    tokens = read_static("css", "tokens.css")
    assert "--tag-h: 16px;" in tokens and "--tag-size: 12px;" in tokens


def test_outlines_are_2_px_3_px_when_hovered_and_a_selected_one_has_a_black_ring_and_a_white_halo():
    tokens = read_static("css", "tokens.css")
    for token in (
        "--box-outline-px: 2;",
        "--box-outline-strong-px: 3;",
        "--box-halo-strong-px: 1.5;",
        "--box-ring-px: 1;",
    ):
        assert token in tokens, token
    css = read_static("css", "overlays.css")
    selected = css[css.index(".box-shape.is-selected {") :].split("}")[0]
    assert (
        "--halo: var(--box-halo-strong-px);" in selected and "--halo-color: var(--handle-fill);" in selected
    )
    rings = css[css.index(".box-shape {\n  --width") :].split("}")[0]
    assert "var(--box-ring-px))) var(--handle-ring)," in rings
    assert ".poly-line { stroke: var(--c); stroke-width: calc(var(--u) * 2); }" in css
    assert ".poly-shape:is(.is-hovered, .is-selected) .poly-line { stroke-width: calc(var(--u) * 3); }" in css


def test_a_crowded_tag_folds_into_a_tick_and_comes_back_on_hover():
    css = read_static("css", "overlays.css")
    assert ".box-chip.is-tick > * { display: none; }" in css
    assert ".sg-tag.is-tick + .sg-tick { display: block; }" in css
    assert ".sg-box:is(:hover, .is-hovered) > .sg-tag.is-tick { display: flex; }" in css


def test_a_tag_shows_its_whole_name_and_keeps_to_its_shape_only_when_it_sits_inside_it():
    css = read_static("css", "overlays.css")
    chip = css[css.index("\n.box-chip {") :].split("}")[0]
    assert "inline-size: max-content;" in chip and "max-inline-size: 16rem;" in chip
    assert ".box-chip.is-inside { max-inline-size: max(calc(100% * var(--zoom, 1)), 3rem); }" in css
    assert ".is-hovered) > .box-chip { max-inline-size: none; }" in css


def test_the_brush_and_the_eraser_work_under_the_suggestions():
    css = read_static("css", "overlays.css")
    tools = '[data-tool="box"], [data-tool="pan"], [data-tool="brush"], [data-tool="eraser"]'
    assert f".canvas:is({tools}) .sg-box {{ pointer-events: none; }}" in css
