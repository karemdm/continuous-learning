# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json, read_static

from continuous_learning.core.errors import texts

MODULE = ("components", "evaluate-boxes.js")
VERDICT_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "compare-verdict.js").as_uri())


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


@needs_node
def test_evaluate_and_compare_use_one_metric_face_and_see_errors_opens_the_errors_of_a_class():
    shown = dom_run(
        MODULE,
        """
        const estimate = { value: 0.5, low: 0.4, high: 0.6 };
        const measure = {
          status: "measured", floor: 5, n: { images: 20, instances: 40 }, map50: estimate, map50_95: estimate, recall: estimate,
          precision: estimate, complete: { images: 20, of: 20 },
          classes: [{ class: "c1", images: 20, instances: 40, enough: true, ap50: estimate, recall: estimate },
            { class: "c2", images: 0, instances: 0, enough: true }],  // no boxes kept to measure: no errors to see
        };
        const classes = [{ id: "c1", name: "Cat", color: "#ff0000" }, { id: "c2", name: "Car", color: "#0000ff" }];
        const opened = [];
        const drawn = mod.drawBoxMeasure({ measure }, classes, { reference: 20, dataHref: "#/data", onErrors: (id) => opened.push(id) });
        const plain = mod.drawBoxMeasure({ measure }, classes, { reference: 20, dataHref: "#/data" });
        const see = drawn.querySelectorAll("tbody button");
        see.forEach((button) => button.click());
        const verdicts = await import("""
        + VERDICT_URL
        + """);
        const side = (model) => ({ model, map50: 0.4 });
        const verdict = verdicts.drawVerdict({
          primary: "map50", verdict: "better", a: side(1), b: side(2), floor: 5, n: { images: 20, instances: 50 }, groups: 18,
          difference: { value: 0.1, low: 0.01, high: 0.2 }, classes: [], groups_computed: true, small_sample: true,
        }, [], [], [], "p1");
        const faces = (node) => [...new Set(node.querySelectorAll(".metric-value").map((value) => value.className))];
        return {
          faces: [faces(drawn), faces(verdict)], mono: verdict.querySelectorAll(".mono").length,
          see: see.map((button) => button.textContent), opened, plain: plain.querySelectorAll("tbody button").length,
          ranges: [...new Set(drawn.querySelectorAll(".box-tile .metric-range").map((range) => range.textContent))],
          entry: drawn.querySelectorAll(".errors-entry").length, gloss: drawn.textContent.includes("ui.evaluate.box.gloss"), image: verdict.querySelectorAll("[role=img]").length > 0,
          note: verdict.querySelectorAll(".chip.chip-note").length > 0, warn: verdict.querySelectorAll(".chip-warn").length,
        };
        """,
    )
    assert shown["faces"] == [["metric-value"], ["metric-value"]] and shown["mono"] == 0
    assert shown["see"] == ["ui.evaluate.errors.see"] and shown["opened"] == ["c1"] and shown["plain"] == 0
    assert shown["entry"] == 0 and shown["gloss"] is True
    assert shown["ranges"] == ["ui.models.measure.interval"]  # the value once, then its interval
    assert shown["image"] is True and shown["note"] is True and shown["warn"] == 0


@needs_node
def test_a_class_the_version_did_not_train_says_so_instead_of_a_zero():
    shown = dom_run(
        MODULE,
        """
        const estimate = { value: 0, low: 0, high: 0.5 };
        const measure = {
          status: "measured", floor: 5, n: { images: 20, instances: 40 }, map50: estimate, complete: { images: 20, of: 20 },
          classes: [{ class: "c1", images: 10, instances: 20, enough: true, ap50: estimate, recall: estimate },
            { class: "c2", images: 10, instances: 20, enough: true, ap50: estimate, recall: estimate }],
        };
        const classes = [{ id: "c1", name: "Cat", color: "#ff0000" }, { id: "c2", name: "Car", color: "#0000ff" }];
        const cells = (card) => mod.drawBoxMeasure(card, classes, { reference: 20, dataHref: "#/data" }).querySelectorAll("tbody tr").map((row) => row.textContent.includes("ui.evaluate.box.row_untrained"));
        return [cells({ measure, classes: ["c1"] }), cells({ measure })];
        """,
    )
    assert shown == [[False, True], [False, False]]


def test_the_errors_button_sits_next_to_the_version_and_the_words_exist():
    css = read_static("css", "models.css")
    assert "box-tile-main .metric-value" not in css and "difference-track" not in css
    page = read_static("js", "pages", "evaluate.js")
    assert "errorsButton" in page and "classId" in page
    for language in ("en", "pt"):
        assert "ui.evaluate.errors.see" in texts(language)
        assert texts(language)["ui.models.versions.measured_boxes"].startswith("mAP50")


@needs_node
def test_a_box_version_that_learned_from_all_the_images_kept_to_measure_says_why_it_has_no_measure():
    shown = dom_run(
        MODULE,
        """
        const card = { number: 1, measure: { status: "none", n: { images: 0 }, similar_to_example: 3 } };
        const element = mod.drawBoxMeasure(card, [], { reference: 3, dataHref: "#/p/p1/data" });
        return [element.querySelector("p").textContent, element.querySelectorAll(".similar-note").length];
        """,
    )
    assert shown == ["ui.evaluate.all_left_out", 0]
    for language in ("en", "pt"):
        words = texts(language)
        assert (
            "{shown}" in words["ui.evaluate.all_left_out.other"]
            and "{model}" in words["ui.evaluate.model_left_out"]
        )


@needs_node
def test_the_table_of_the_precision_recall_curve_opens_with_the_button_every_chart_uses():
    shown = dom_run(
        MODULE,
        """
        const estimate = { value: 0.5, low: 0.4, high: 0.6 };
        const curve = { recall: [0, 0.5, 1], precision: [1, 0.5, 0] };
        const measure = {
          status: "measured", floor: 5, n: { images: 20, instances: 40 }, map50: estimate, map50_95: estimate, recall: estimate,
          precision: estimate, complete: { images: 20, of: 20 }, classes: [], curve,
        };
        const figure = mod.drawBoxMeasure({ measure }, [], { reference: 20, dataHref: "#/data" }).querySelector(".pr-figure");
        const toggle = figure.querySelector(".chart-table-toggle");
        const before = figure.querySelector(".chart-table").hidden;
        toggle.click();
        return { before, after: figure.querySelector(".chart-table").hidden, details: figure.querySelectorAll("details").length };
        """,
    )
    assert shown == {"before": True, "after": False, "details": 0}
