import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_an_anomaly_measure_with_not_enough_data_has_no_class_list_and_says_both_counts():
    code = (STATIC_DIR / "js" / "components" / "evaluate-measure.js").read_text(encoding="utf-8")
    anomaly = code.index("Array.isArray(measure.classes)")
    assert anomaly < code.index(
        "measure.classes.filter"
    )  # the anomaly measure is answered before the class list
    assert "ui.models.versions.not_enough_anomaly" in code[anomaly : code.index("measure.classes.filter")]


def test_an_anomaly_measure_is_drawn_before_any_score_of_a_classification_is_read():
    code = (STATIC_DIR / "js" / "components" / "evaluate-measure.js").read_text(encoding="utf-8")
    auroc = code.index("if (measure.auroc)")
    assert auroc < code.index(
        'tile(t("ui.evaluate.macro"), "macro_f1")'
    )  # macro-F1 is not in an anomaly measure
    assert (
        "drawAnomalyMeasure(card, [intervalHow(measure), similarNote(measure)])" in code[auroc : auroc + 400]
    )


@needs_node
def test_an_anomaly_version_that_misses_most_defects_says_so_before_making_it_current():
    steps = node_json(
        ("components", "evaluate-measure.js"),
        "evaluateNext",
        "[evaluateNext({status: 'measured', shown: 2, current: 1, measured: 1, missed: true}),"
        " evaluateNext({status: 'none', shown: 2, current: 1, measured: 0, missed: true}),"
        " evaluateNext({status: 'measured', shown: 2, current: 1, measured: 1})]",
    )
    assert steps == ["missed", "reserve", "current"]


@needs_node
def test_evaluate_says_how_many_likely_answers_are_right_and_suggests_one_next_step():
    # "1,00 delas estão certas" read a share as a count, and the page ended with no next step
    expression = (
        "[likelyText({n: 58, share: 0.97, accuracy: 1}, 2, 0.9),"
        " likelyText({n: 200, share: 0.5, accuracy: 0.995}, 0, 0.9),"
        " likelyText({n: 3, share: 0.1, right: 3, min_answers: 10, accuracy: null}, 1, 0.9),"
        " [0.93, 0.85, 0.8].map((low) => likelyText({n: 40, share: 0.5, right: 38,"
        " accuracy: {value: 0.95, low, high: low === 0.8 ? 0.88 : 0.99}}, 0, 0.9).key),"
        " likelyText({n: 40, share: 0.5, right: 38,"
        " accuracy: {value: 0.95, low: 0.851, high: 0.991}}, 0, 0.9),"
        " [['not_enough_data', 1, 1, 0], ['none', 1, 1, 0], ['measured', 2, 1, 2], ['measured', 1, null, 1],"
        " ['unscored', 1, 1, 1], ['measured', 1, 1, 1], ['measured', 2, 2, 2]]"
        ".map(([status, shown, current, measured]) => evaluateNext({status, shown, current, measured}))]"
    )
    perfect, almost, few, verdicts, ranged, steps = node_json(
        ("components", "evaluate-measure.js"), "evaluateNext, likelyText", expression
    )
    assert perfect["params"] == {"n": "58", "share": "97%", "right": "58", "accuracy": "100%", "dont": "2"}
    assert (almost["params"]["right"], almost["params"]["accuracy"]) == (
        "199",
        "99%",
    )  # never 100% with a mistake
    # 3 of 3 right is no share: only the counts, as on the coverage curve
    assert few == {
        "key": "ui.evaluate.measure.likely_few",
        "params": {"n": "3", "share": "10%", "dont": "1", "right": "3", "min": "10"},
    }
    assert verdicts == [f"ui.evaluate.measure.likely_{name}" for name in ("reaches", "unsure", "below")]
    assert {key: ranged["params"][key] for key in ("low", "high", "target")} == {
        "low": "85%",
        "high": "100%",
        "target": "90%",
    }
    assert steps == ["reserve", "reserve", "current", "current", "label", "label", "compare"]
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        likely = texts["ui.evaluate.measure.likely"]
        assert "{right}" in likely and "{accuracy}" in likely
        for name in ("reaches", "below", "unsure"):
            assert all(
                f"{{{key}}}" in texts[f"ui.evaluate.measure.likely_{name}"]
                for key in ("low", "high", "target")
            )
        assert (
            "{min}" in texts["ui.evaluate.measure.likely_few"]
            and "{right}" in texts["ui.evaluate.measure.likely_few"]
        )
        assert not texts["ui.evaluate.curve.axis"].startswith("x:")
    evaluate = read_static("js", "pages", "evaluate.js")
    assert "nextHost" in evaluate and "drawNext(project, card, data.suggesting, cards)" in evaluate


def test_the_bar_of_a_class_kept_to_measure_fills_to_the_floor_and_warns_below_it():
    code = read_static("js", "components", "evaluate-measure.js")
    assert "export function floorBar(count, floor, name)" in code
    assert "max: String(floor), value: String(Math.min(count, floor))" in code
    assert '" is-below"' in code and "floorBar(count, floor, item.name)" in code
    assert (
        "Math.max(...Object.values(reference.per_class)" not in code
    )  # no scale relative to the largest class
