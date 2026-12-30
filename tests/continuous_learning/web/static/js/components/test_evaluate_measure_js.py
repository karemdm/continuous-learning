# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "evaluate-measure.js")


@needs_node
def test_an_anomaly_measure_with_not_enough_data_has_no_class_list_and_says_both_counts():
    shown = dom_run(
        MODULE,
        """
        const drawn = mod.drawMeasure({ measure: { status: "not_enough_data", normal: 3, abnormal: 1, floor: 10 } }, [], { mode: "count" }, () => {});
        return [drawn.querySelector("[role=status]").textContent, drawn.querySelectorAll("table").length];
        """,
    )
    assert shown == ["ui.models.versions.not_enough_anomaly", 0]


@needs_node
def test_an_anomaly_measure_is_drawn_before_any_score_of_a_classification_is_read():
    shown = dom_run(
        MODULE,
        """
        const share = { hits: 6, n: 12, value: 0.5, low: 0.2, high: 0.8 };
        const measure = { status: "measured", n: 30, auroc: { value: 0.9, low: 0.8, high: 0.95 }, at_threshold: { defects_found: share, normal_flagged: share } };
        const drawn = mod.drawMeasure({ measure }, [], { mode: "count" }, () => {});  // no macro_f1 in an anomaly measure
        return [drawn.querySelectorAll(".metric-label").map((label) => label.textContent), drawn.querySelector("details.anomaly-rank") !== null, drawn.querySelectorAll(".metric .interval-bar").length];
        """,
    )
    assert shown == [
        ["ui.evaluate.anomaly.found", "ui.evaluate.anomaly.flagged", "ui.models.compare.auroc"],
        True,
        3,
    ]


@needs_node
def test_an_anomaly_version_that_misses_most_defects_says_so_before_making_it_current():
    steps = node_json(
        MODULE,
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
    perfect, almost, few, verdicts, ranged, steps = node_json(MODULE, "evaluateNext, likelyText", expression)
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


def test_evaluate_starts_with_the_summary_and_the_next_step():
    evaluate = read_static("js", "pages", "evaluate.js")
    assert (
        "nextHost" in evaluate
        and "drawNext(project, card, data.suggesting, cards, data.reference ?? null, data.unlabeled)"
        in evaluate
        and "body.replaceChildren(nextHost," in evaluate
    )


@needs_node
def test_the_bar_of_a_class_kept_to_measure_fills_to_the_floor_and_warns_below_it():
    shown = dom_run(
        MODULE,
        """
        const classes = [{ id: "a", name: "A", color: "#ff0000" }, { id: "b", name: "B", color: "#00ff00" }];
        const drawn = mod.drawReferenceSet({ total: 260, per_class: { a: 250, b: 10 }, paired: 0, floor: 20 }, classes);
        return drawn.querySelectorAll("progress").map((bar) => [bar.className, bar.getAttribute("max"), bar.getAttribute("value"), bar.getAttribute("aria-label")]);
        """,
    )
    # the scale is the floor, never the largest class
    assert shown == [["mini-bar", "20", "20", "A"], ["mini-bar is-below", "20", "10", "B"]]


@needs_node
def test_the_bar_of_a_class_kept_to_measure_speaks_its_real_count_and_the_floor():
    shown = dom_run(
        MODULE,
        """
        const classes = [{ id: "a", name: "A", color: "#ff0000" }];
        const drawn = mod.drawReferenceSet({ total: 250, per_class: { a: 250 }, paired: 0, floor: 20 }, classes);
        return drawn.querySelectorAll("progress").map((bar) => bar.getAttribute("aria-valuetext"));
        """,
    )
    assert shown == ["ui.evaluate.reference.value"]


@needs_node
def test_a_measured_classification_draws_the_confusion_matrix_and_its_toggle_changes_the_mode():
    shown = dom_run(
        MODULE,
        """
        const range = { value: 0.8, low: 0.7, high: 0.9 };
        const classes = [{ id: "a", name: "Cat", color: "#000000" }, { id: "b", name: "Dog", color: "#ffffff" }];
        const measure = { status: "measured", n: 40, floor: 10, macro_f1: range, accuracy: range, balanced_accuracy: range,
          classes: [{ class: "a", n: 20, enough: true, recall: range }, { class: "b", n: 20, enough: true, recall: range }],
          confusion: { classes: ["a", "b"], counts: [[18, 2], [4, 16]] } };
        const view = { mode: "counts" };
        let redrawn = 0;
        const drawn = mod.drawMeasure({ measure }, classes, view, () => { redrawn += 1; });
        const buttons = drawn.querySelectorAll(".segmented button");
        const pressed = buttons.map((button) => button.getAttribute("aria-pressed"));
        buttons[1].click();
        const bars = drawn.querySelectorAll(".metric .interval-bar").length;
        return [drawn.querySelectorAll("td.matrix-cell").length, pressed, view.mode, redrawn, bars];
        """,
    )
    assert shown == [4, ["true", "false"], "rows", 1, 3]


@needs_node
def test_the_table_per_class_shows_recall_precision_and_f1_and_a_dash_for_a_class_never_answered():
    shown = dom_run(
        MODULE,
        """
        const range = { value: 0.8, low: 0.7, high: 0.9 };
        const none = { value: null, low: null, high: null };
        const classes = [{ id: "a", name: "Cat", color: "#000000" }, { id: "b", name: "Dog", color: "#ffffff" }];
        const measure = { status: "measured", n: 40, floor: 10, macro_f1: range, accuracy: range, balanced_accuracy: range,
          classes: [{ class: "a", n: 20, enough: true, recall: range, precision: range, f1: range },
            { class: "b", n: 20, enough: true, recall: range, precision: none, f1: range }],
          confusion: { classes: ["a", "b"], counts: [[18, 2], [4, 16]] } };
        const drawn = mod.drawMeasure({ measure }, classes, { mode: "counts" }, () => {});
        const table = drawn.querySelectorAll("table")[0];
        const heads = table.querySelectorAll("th").map((cell) => cell.textContent);
        const cells = table.querySelectorAll("tbody tr").map((row) => row.querySelectorAll("td.num").map((cell) => cell.textContent));
        return [heads, cells];
        """,
    )
    heads, cells = shown
    assert heads[2:5] == ["ui.evaluate.recall", "ui.evaluate.precision", "ui.evaluate.f_score"]
    assert cells[0][1:] == ["0.80 (0.70–0.90)"] * 3
    assert cells[1][1:] == ["0.80 (0.70–0.90)", "–", "0.80 (0.70–0.90)"]


@needs_node
def test_the_likely_counts_of_the_measure_and_the_suggestions_are_two_sentences():
    shown = dom_run(
        MODULE,
        """
        const range = { value: 0.8, low: 0.7, high: 0.9 };
        const classes = [{ id: "a", name: "Cat", color: "#000000" }, { id: "b", name: "Dog", color: "#ffffff" }];
        const measure = { status: "measured", n: 40, floor: 10, macro_f1: range, accuracy: range, balanced_accuracy: range,
          likely: { n: 0 }, dont_know: { n: 40 }, classes: [], confusion: { classes: ["a", "b"], counts: [[18, 2], [4, 16]] } };
        const suggested = { n: 3, likely: 0, uncertain: 0, dont_know: 3 };
        const drawn = mod.drawMeasure({ measure, suggested }, classes, { mode: "counts" }, () => {});
        const hints = drawn.querySelectorAll(".metric").map((tile) => tile.querySelectorAll(".metric-note")[0].textContent);
        return [drawn.querySelectorAll("p.muted").map((p) => p.textContent), hints];
        """,
    )
    sentences, hints = shown
    assert sentences[:2] == ["ui.evaluate.measure.no_likely", "ui.models.runs.levels"]
    # each score says what it is where it first appears, for someone who never met Macro-F1
    assert hints == [f"ui.evaluate.hint.{key}" for key in ("macro", "accuracy", "balanced_accuracy")]


@needs_node
def test_a_version_measured_before_the_images_kept_now_asks_to_learn_again():
    expression = (
        "[evaluateNext({status: 'not_enough_data', shown: 1, current: 1, measured: 0, newer: true}),"
        " evaluateNext({status: 'not_enough_data', shown: 1, current: 1, measured: 0}),"
        " evaluateNext({status: 'measured', shown: 1, current: 1, measured: 1, newer: true})]"
    )
    assert node_json(MODULE, "evaluateNext", expression) == ["learn_again", "reserve", "label"]


@needs_node
def test_the_intervals_are_drawn_among_images_when_no_image_was_grouped_with_another():
    shown = dom_run(
        MODULE,
        """
        const how = (groups) => mod.intervalHow({ primary: "miou", n: { images: 36, pixels: 9000 }, groups, resamples: 1000 }).textContent;
        return [how(36), how(30)];
        """,
    )
    assert shown == ["ui.evaluate.measure.how_images", "ui.evaluate.measure.how"]


@needs_node
def test_a_multi_label_measure_is_drawn_with_plain_scores_and_no_matrix():
    shown = dom_run(
        MODULE,
        """
        const item = { class: "c1", n: 3, enough: false, recall: 0.5, precision: 1, f1: 0.67, ap: 0.8 };
        const measure = { multi_label: true, status: "not_enough_data", n: 8, floor: 10, classes: [item] };
        const drawn = mod.drawMeasure({ measure }, [], { mode: "count" }, () => {});
        return [drawn.textContent.includes("NaN"), drawn.querySelectorAll("table.matrix").length, drawn.querySelectorAll("tbody tr").length];
        """,
    )
    assert shown == [False, 0, 1]
