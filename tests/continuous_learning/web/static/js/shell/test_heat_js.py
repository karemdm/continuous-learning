from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_score_map_colours_follow_the_ramp_and_stay_inside_it():
    names = "HEAT_TOKENS, parseHex, rampColor, gridPixels"
    expression = (
        "(() => { const stops = [[0, 0, 0], [100, 100, 100], [200, 200, 200]];"
        " return [parseHex('#fde725'), parseHex('nope'), rampColor(stops, 0), rampColor(stops, 0.25),"
        " rampColor(stops, 1), rampColor(stops, 7), rampColor(stops, -1), rampColor(stops, NaN),"
        " Array.from(gridPixels(stops, [0, 1])), HEAT_TOKENS.length]; })()"
    )
    found = node_json(("shell", "heat.js"), names, expression)
    assert found[:2] == [[253, 231, 37], [0, 0, 0]]
    assert found[2:8] == [[0, 0, 0], [50, 50, 50], [200, 200, 200], [200, 200, 200], [0, 0, 0], [0, 0, 0]]
    assert found[8] == [0, 0, 0, 255, 200, 200, 200, 255]
    assert found[9] == 7
