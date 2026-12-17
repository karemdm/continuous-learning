from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts


@needs_node
def test_the_measure_of_boxes_places_its_interval_and_names_the_class_under_the_floor():
    names = "barPlaces, shortClass, referenceLeft, completeWord, curveDrawing"
    classes = "[{class: 'a', instances: 12, enough: true}, {class: 'b', instances: 4, enough: false},"
    classes += " {class: 'c', instances: 7, enough: false}]"
    curve = "{recall: [0, 0.5, 1], precision: [1, 0.5, 0]}"
    box = "{width: 120, height: 120, left: 10, right: 10, top: 10, bottom: 10}"
    expression = (
        "[barPlaces({value: 0.41, low: 0.3, high: 0.52}), barPlaces({value: 1.2, low: -0.1, high: 1}, 100),"
        f" shortClass({{classes: {classes}}}), shortClass({{classes: []}}),"
        " referenceLeft({subset: {total: 1214}}, 1198), referenceLeft({subset: {total: 10}}, 10),"
        " referenceLeft({}, 3), completeWord({images: 3, of: 3}), completeWord({images: 1, of: 3}),"
        f" completeWord(undefined), curveDrawing({curve}, {{value: 0.5}}, {{value: 0.5}}, {box})]"
    )
    bar, clipped, short, none, left, same, unknown, all_, some, missing, drawing = node_json(
        ("components", "evaluate-boxes.js"), names, expression
    )
    assert bar == {"low": 28.8, "high": 49.9, "point": 39.4}
    assert clipped == {"low": 0, "high": 100, "point": 100}
    assert short == {"class": "b", "instances": 4} and none is None
    assert left == {"made": 1214, "left": 1198} and same is None and unknown is None
    assert (all_, some, missing) == ("all", "some", "none")
    assert drawing["line"] == "10,10 60,60 110,110" and drawing["point"] == {"x": 60, "y": 60}
    assert [tick["at"] for tick in drawing["ticks"]] == [0, 0.25, 0.5, 0.75, 1]


def test_evaluate_and_compare_use_one_metric_face_and_see_errors_is_next_to_the_version():
    boxes = read_static("js", "components", "evaluate-boxes.js")
    compare = read_static("js", "components", "compare-verdict.js")
    page = read_static("js", "pages", "evaluate.js")
    css = read_static("css", "models.css")
    assert (
        "metric-value mono" not in boxes and "metric-value mono" not in compare and "num mono" not in compare
    )
    assert "box-tile-main .metric-value" not in css and "difference-track" not in css
    assert 'role: "img"' in compare and "chip chip-note" in compare and "chip-warn" not in compare
    assert "errorsButton" in page and "ui.evaluate.errors.see" in boxes and "classId" in page
    assert "errors-entry" not in boxes
    for language in ("en", "pt"):
        assert "ui.evaluate.errors.see" in texts(language)
        assert texts(language)["ui.models.versions.measured_boxes"].startswith("mAP50")
