import pytest
from tests.continuous_learning.web.page_helpers import color_math, needs_node


@needs_node
def test_hex_and_hsv_convert_both_ways_for_the_corners_of_the_space():
    assert color_math("[hsvToHex(0, 100, 100), hsvToHex(120, 100, 100), hsvToHex(240, 100, 100)]") == [
        "#ff0000",
        "#00ff00",
        "#0000ff",
    ]
    assert color_math(
        "[hsvToHex(0, 0, 100), hsvToHex(200, 50, 0), hsvToHex(360, 100, 100), hsvToHex(-120, 100, 100)]"
    ) == [
        "#ffffff",
        "#000000",
        "#ff0000",
        "#0000ff",
    ]
    assert color_math('hexToHsv("#ff8000")') == {"h": pytest.approx(30.1, abs=0.1), "s": 100, "v": 100}
    assert color_math('hexToHsv("#000000")') == {"h": 0, "s": 0, "v": 0}


@needs_node
def test_every_colour_survives_a_round_trip_through_hsv():
    expression = (
        "(() => { const bad = []; for (let r = 0; r < 256; r += 5) for (let g = 0; g < 256; g += 5)"
        " for (let b = 0; b < 256; b += 5) {"
        " const hex = '#' + [r, g, b].map((n) => n.toString(16).padStart(2, '0')).join('');"
        " const { h, s, v } = hexToHsv(hex); if (hsvToHex(h, s, v) !== hex) bad.push(hex); } return bad; })()"
    )
    assert color_math(expression) == []


@needs_node
def test_the_keys_move_the_handles_and_stop_at_the_ends():
    expression = (
        '[areaKey("ArrowRight", false, {s: 50, v: 50}), areaKey("ArrowUp", true, {s: 50, v: 95}),'
        ' areaKey("ArrowLeft", false, {s: 0, v: 5}), areaKey("End", false, {s: 3, v: 3}),'
        ' areaKey("a", false, {s: 1, v: 1}),'
        ' hueKey("ArrowRight", false, 359.6), hueKey("ArrowLeft", true, 4), hueKey("Home", false, 90),'
        ' hueKey("PageUp", false, 100), hueKey("x", false, 1), isHex("#a1B2c3"), isHex("#a1b2c"),'
        ' isHex("#a1b2c3" + String.fromCharCode(10)),'
        " clamp(5, 0, 3)]"
    )
    assert color_math(expression) == [
        {"s": 51, "v": 50},
        {"s": 50, "v": 100},
        {"s": 0, "v": 5},
        {"s": 100, "v": 3},
        None,
        360,
        0,
        0,
        110,
        None,
        True,
        False,
        False,
        3,
    ]
