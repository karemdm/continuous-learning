from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

EDITOR = ("components", "boxes", "box-editor.js")


@needs_node
def test_the_box_editor_follows_the_measures_of_the_design():
    shown = node_json(
        EDITOR,
        "OPACITY_STEPS, HANDLES, DENSE_BOXES_FROM",
        "[OPACITY_STEPS, HANDLES, DENSE_BOXES_FROM]",
    )
    assert shown == [[0, 20, 35, 70, 100], ["nw", "n", "ne", "e", "se", "s", "sw", "w"], 41]
    click = node_json(("components", "label", "label-config.js"), "CLICK_PX", "CLICK_PX")
    assert click == 4
    chip = node_json(
        ("components", "boxes", "box-editor-state.js"),
        "CHIP_MIN_WIDTH, CHIP_MIN_HEIGHT",
        "[CHIP_MIN_WIDTH, CHIP_MIN_HEIGHT]",
    )
    assert chip == [48, 24]
    # widths are screen pixels at any zoom: one screen pixel is --k
    assert "--k: calc(1px / var(--zoom, 1));" in read_static("css", "overlays.css")
    tokens = read_static("css", "tokens.css")
    for token in (
        "--selected-on-canvas:  #7aa2ff;",
        "--suggest-on-canvas:   #f592cc;",
        "--reference-on-canvas: #5fd0bf;",
    ):
        assert token in tokens, token


@needs_node
def test_a_touch_is_a_tap_under_8_pixels_and_a_finger_takes_the_nearest_handle_within_reach():
    shown = node_json(
        EDITOR,
        "TAP_TOUCH_PX, TOUCH_HIT_PX, pickHandle",
        "[TAP_TOUCH_PX, TOUCH_HIT_PX,"
        " pickHandle({ left: 100, top: 100, width: 200, height: 200 }, 110, 112),"
        " pickHandle({ left: 100, top: 100, width: 200, height: 200 }, 200, 200),"
        " pickHandle({ left: 100, top: 100, width: 30, height: 30 }, 115, 100)]",
    )
    assert shown == [8, 44, "nw", None, None]
