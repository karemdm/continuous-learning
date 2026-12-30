# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_the_marks_of_an_image_say_what_the_type_draws_and_the_overlay_keeps_the_ratio():
    expression = '[stateText({boxes: 2, complete: true, status: "complete"}, (key) => "say:" + key), stateText({boxes: 0}, () => "x")]'
    said, empty = node_json(("components", "status-mark.js"), "stateText", expression)
    assert said == "say:ui.boxes.count, say:ui.status.complete" and empty == ""
    sizes = node_json(
        ("components", "shapes", "shape-overlay.js"),
        "overlaySize",
        "[overlaySize(4000, 2000), overlaySize(80, 60), overlaySize(1000, 3200)]",
    )
    assert sizes == [
        {"width": 1600, "height": 800},
        {"width": 80, "height": 60},
        {"width": 500, "height": 1600},
    ]


@needs_node
def test_the_mark_of_a_thumbnail_says_its_state_what_it_means_and_the_count():
    say = '(key, p = {}) => key + (Object.keys(p).length ? "(" + Object.values(p).join("|") + ")" : "")'
    none, done, empty = node_json(
        ("components", "status-mark.js"),
        "stateHint",
        f"[stateHint({{boxes: 0, complete: true, status: 'no_object'}}, {say}), stateHint({{boxes: 2, complete: true, status: 'complete'}}, {say}),"
        f" stateHint({{boxes: 0}}, {say})]",
    )
    assert none == "ui.status.mark(ui.status.no_object|ui.status.hint.no_object|ui.boxes.count(0))"
    assert (
        done == "ui.status.mark(ui.status.complete|ui.status.hint.complete|ui.boxes.count(2))" and empty == ""
    )
    grid = read_static("js", "components", "grid", "grid-cells.js")
    assert 'marked ? stateHint(image, wordsFor(shaped)) : ""' in grid
    assert (
        '{ class: `thumb-marks${level ? ` is-suggested is-${level}` : ""}`, title: said, "data-said": said }'
        in grid
        and 'el("span", { class: "sr-only", text: said })' in grid
    )
