from tests.continuous_learning.web.page_helpers import read_box_screen, read_static


def test_draw_mode_shows_the_options_of_the_tool_in_a_row_of_44_px_targets_and_fill_holes_is_in_more():
    """Draw mode of a segmentation type: one size slider over the bar, no hint, a 44 px HUD."""
    draw = read_static("css", "draw.css")
    assert ".label-stage.is-draw .poly-options {" in draw
    # the options sit in the row of the name, a row of the grid of Draw mode then, the rest of it hidden
    assert ".label-stage.is-draw > .label-stage-top { display: contents; }" in draw
    assert ".label-stage.is-draw > .label-stage-top > :not(.poly-options) { display: none; }" in draw
    assert "grid-template-rows: auto minmax(0, 1fr) auto auto;" in draw
    assert ".label-stage.is-draw > .draw-bar { display: flex; grid-row: 4; }" in draw
    assert ".brush-size-slider { flex: 1; min-inline-size: 0; block-size: 44px; }" in draw
    assert ".label-stage.is-draw .poly-hud .btn { min-block-size: 44px; }" in draw
    assert "inset-block: calc(44px + 60px + env(safe-area-inset-top, 0px)) auto;" in draw
    screen = read_box_screen()
    assert "!s.brushHinted && !s.draw?.isOpen() &&" in screen
    assert 'label: t("ui.brush.holes"), icon: "brush", onSelect: () => s.editor.brush.fillHoles()' in screen
