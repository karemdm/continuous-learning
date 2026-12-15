from tests.continuous_learning.web.page_helpers import read_box_screen, read_component, read_static


def test_the_box_editor_follows_the_measures_of_the_design():
    editor = read_component("box-editor.js")
    assert "export const OPACITY_STEPS = [0, 20, 35, 70, 100];" in editor
    assert 'export const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];' in editor
    assert "const MIN_IMAGE_PX = 6;" in editor
    assert "export const CLICK_PX = 4;" in read_static("js", "components", "label", "label-config.js")
    assert "const CHIP_MIN_WIDTH = 48;" in editor and "const CHIP_MIN_HEIGHT = 24;" in editor
    css = read_static("css", "overlays.css")
    # widths are screen pixels at any zoom: one screen pixel is --k
    assert "--k: calc(1px / var(--zoom, 1));" in css
    assert "var(--selected-on-canvas)" in css and "var(--handle-ring)" in css and "var(--handle-fill)" in css
    assert "@media (pointer: coarse), (max-width: 767px) { .box-surface { --handle-hit-px: 44; } }" in css
    tokens = read_static("css", "tokens.css")
    for token in (
        "--selected-on-canvas:  #7aa2ff;",
        "--suggest-on-canvas:   #f592cc;",
        "--reference-on-canvas: #5fd0bf;",
    ):
        assert token in tokens, token


def test_the_box_editor_keeps_a_finger_apart_from_a_pinch_and_sizes_touch_targets():
    editor = read_component("box-editor.js")
    # a second finger drops the stroke and is left to the canvas, which sees every finger in the capture phase
    assert "s.fingers.size > 1" in editor and "dropStroke(s);" in editor
    canvas = read_static("js", "components", "label-canvas.js")
    assert "onFingerDown(s, event), true);" in canvas and 's.gesture = { kind: "pinch"' in canvas
    # a touch is a tap under 8 px (gesture detection, not a box size); no minimum box size
    assert "export const TAP_TOUCH_PX = 8;" in editor and "MIN_TOUCH_BOX_PX" not in editor
    assert "export const TOUCH_HIT_PX = 44;" in editor and "export function pickHandle(" in editor
    assert "onReject" not in editor
    screen = read_box_screen()
    assert "onReject" not in screen and "too_small" not in screen
