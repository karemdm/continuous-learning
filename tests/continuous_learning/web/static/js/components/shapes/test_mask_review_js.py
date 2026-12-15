from tests.continuous_learning.web.page_helpers import read_box_screen, read_shapes_group, read_static


def test_correct_on_a_suggested_mask_paints_and_erases_and_sends_the_pixels_with_the_answer():
    review = read_shapes_group("review")
    assert "createMaskFix({" in review and "fix.element" in review
    assert 'action: "correct", png: pngOf(s, item)' in review and "fix.touched(item)" in review
    # nothing left of the suggestion is not an answer; Esc gives the pixels back as the model made them
    assert "ui.maskreview.fix.empty" in review and "fix.restore(item)" in review
    pad = read_static("js", "components", "shapes", "mask-fix.js")
    assert 'event.button === 2 || s.tool === "eraser"' in pad and "setPointerCapture" in pad
    assert "stroke.erase ? 0 : 1" in pad and "remember(item.history, item.set)" in pad
    screen = read_box_screen()
    assert "s.shaped && editing ? [fixTools(s)] : []" in screen and "function fixKeys(s)" in screen
    assert '"box.undo_stroke"' in screen and "ui.maskreview.keys.fix_undo" in screen
    css = read_static("css", "overlays.css")
    assert ".sg-paint { position: absolute; inset: 0;" in css and "touch-action: none" in css
