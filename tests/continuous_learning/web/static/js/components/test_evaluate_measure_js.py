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


def test_an_anomaly_measure_shows_the_auroc_before_any_score_of_a_classification_is_read():
    code = (STATIC_DIR / "js" / "components" / "evaluate-measure.js").read_text(encoding="utf-8")
    auroc = code.index("if (measure.auroc)")
    assert auroc < code.index(
        'tile(t("ui.evaluate.macro"), "macro_f1")'
    )  # macro-F1 is not in an anomaly measure
    assert "measureTiles(card)" in code[auroc : auroc + 400]


@needs_node
def test_evaluate_says_how_many_likely_answers_are_right_and_suggests_one_next_step():
    # issue #1154: "1,00 delas estão certas" read a share as a count, and the page ended with no next step
    expression = (
        "[likelyParams({n: 58, share: 0.97, accuracy: 1}, 2),"
        " likelyParams({n: 200, share: 0.5, accuracy: 0.995}, 0),"
        " [['not_enough_data', 1, 1, 0], ['none', 1, 1, 0], ['measured', 2, 1, 2], ['measured', 1, null, 1],"
        " ['unscored', 1, 1, 1], ['measured', 1, 1, 1], ['measured', 2, 2, 2]]"
        ".map(([status, shown, current, measured]) => evaluateNext({status, shown, current, measured}))]"
    )
    perfect, almost, steps = node_json(
        ("components", "evaluate-measure.js"), "evaluateNext, likelyParams", expression
    )
    assert perfect == {"n": "58", "share": "97%", "right": "58", "accuracy": "100%", "dont": "2"}
    assert (almost["right"], almost["accuracy"]) == ("199", "99%")  # rounded down: never 100% with a mistake
    assert steps == ["reserve", "reserve", "current", "current", "label", "label", "compare"]
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        likely = texts["ui.evaluate.measure.likely"]
        assert "{right}" in likely and "{accuracy}" in likely
        assert not texts["ui.evaluate.curve.axis"].startswith("x:")
    evaluate = read_static("js", "pages", "evaluate.js")
    assert "nextHost" in evaluate and "drawNext(project, card, data.current, cards)" in evaluate
