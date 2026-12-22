# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "evaluate-multi.js")

ROW = "{ class: 'c1', n: 12, enough: true, tp: 9, fp: 3, fn: 3, recall: 0.75, precision: 0.75, f1: 0.75, ap: 0.8 }"
SHORT = (
    "{ class: 'c2', n: 4, enough: false, tp: 2, fp: 0, fn: 2, recall: 0.5, precision: 1, f1: 0.67, ap: 0.9 }"
)
CLASSES = "[{ id: 'c1', name: 'daisy', color: '#fff' }, { id: 'c2', name: 'outdoor', color: '#000' }]"
HEAD = "{ thresholds: { c1: { threshold: 0.5, source: 'default' }, c2: { threshold: 0.1562, source: 'support' } } }"


@needs_node
def test_a_class_below_the_floor_shows_its_count_and_threshold_but_no_score():
    rows = dom_run(
        MODULE,
        f"""
        const measure = {{ multi_label: true, status: "not_enough_data", n: 14, floor: 10, classes: [{ROW}, {SHORT}] }};
        const drawn = mod.drawMultiMeasure({{ measure, head: {HEAD} }}, {CLASSES});
        return [drawn.querySelector("[role=status]") !== null, drawn.querySelectorAll("tbody tr").map((row) => row.querySelectorAll("td.num").map((cell) => cell.textContent))];
        """,
    )
    assert rows == [True, [["12", "0.75", "0.75", "0.75", "0.80", "0.50"], ["4", "–", "–", "–", "–", "0.16"]]]


@needs_node
def test_a_measured_multi_label_version_shows_plain_scores_of_the_whole_set():
    shown = dom_run(
        MODULE,
        f"""
        const measure = {{ multi_label: true, status: "measured", n: 20, floor: 10, classes: [{ROW}], micro_f1: 0.8, macro_f1: 0.75, mean_ap: 0.81, subset_accuracy: 0.6, hamming_loss: 0.1 }};
        const drawn = mod.drawMultiMeasure({{ measure }}, {CLASSES});
        return [drawn.querySelectorAll(".metric-label").map((label) => label.textContent), drawn.querySelectorAll(".metric-value").map((value) => value.textContent), drawn.querySelectorAll(".metric-range").length];
        """,
    )
    assert shown == [
        [
            "ui.evaluate.multi.micro",
            "ui.evaluate.macro",
            "ui.evaluate.multi.mean_ap",
            "ui.evaluate.multi.subset",
            "ui.evaluate.multi.hamming",
        ],
        ["0.80", "0.75", "0.81", "0.60", "0.10"],
        0,
    ]


@needs_node
def test_a_missing_score_is_a_dash_never_nan():
    shown = dom_run(
        MODULE,
        "return [mod.plainScore(null), mod.plainScore(undefined), mod.plainScore(Number.NaN), mod.plainScore(0)];",
    )
    assert shown == ["–", "–", "–", "0.00"]


@needs_node
def test_a_card_that_does_not_apply_to_several_classes_says_why_under_its_title():
    shown = dom_run(
        MODULE,
        """
        const drawn = mod.drawMultiNote("evaluate-likely-title", "ui.likely.title", "ui.evaluate.multi.likely_none");
        return [drawn.getAttribute("aria-labelledby"), drawn.querySelector("h2").id, drawn.querySelector("h2").textContent, drawn.querySelector("p").textContent];
        """,
    )
    assert shown == [
        "evaluate-likely-title",
        "evaluate-likely-title",
        "ui.likely.title",
        "ui.evaluate.multi.likely_none",
    ]
