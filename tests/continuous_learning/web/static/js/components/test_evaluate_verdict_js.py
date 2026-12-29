# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "evaluate-verdict.js")
KEYS = ("right", "anomaly", "score", "perfect", "left_out")


@needs_node
def test_each_type_gets_one_plain_sentence_and_a_perfect_result_is_flagged():
    shown = dom_run(
        MODULE,
        """
        const one = { number: 1, measure: { status: "measured", primary: "macro_f1", n: 127, accuracy: { value: 1 } } };
        const some = { number: 2, measure: { status: "measured", primary: "macro_f1", n: 10, accuracy: { value: 0.7 } } };
        const boxes = { number: 3, measure: { status: "measured", primary: "map50", n: { images: 9 }, map50: { value: 0.41 } } };
        const multi = { number: 4, measure: { status: "measured", multi_label: true, n: 5, micro_f1: 0.996, accuracy: { value: 0.2 } } };
        const shares = { defects_found: { hits: 4, n: 4 }, normal_flagged: { hits: 0, n: 6 } };
        const anomaly = { number: 5, measure: { status: "measured", primary: "auroc", auroc: { value: 1 }, n: 10, at_threshold: shares } };
        const none = { number: 6, measure: { status: "not_enough_data" } };
        const read = (card, masks) => { const v = mod.verdictOf(card, masks); return v && [v.text, v.perfect]; };
        return [read(one), read(some), read(boxes), read(boxes, true), read(multi), read(anomaly), read(none)];
        """,
    )
    assert shown == [
        ["ui.evaluate.verdict.right", True],
        ["ui.evaluate.verdict.right", False],
        ["ui.evaluate.verdict.score", False],
        ["ui.evaluate.verdict.score", False],
        ["ui.evaluate.verdict.score", True],
        ["ui.evaluate.verdict.anomaly", True],
        None,
    ]


def test_the_sentences_exist_in_both_languages_with_their_values():
    for language in ("pt", "en"):
        found = texts(language)
        for key in KEYS:
            assert found[f"ui.evaluate.verdict.{key}"], (language, key)
        assert "{right}" in found["ui.evaluate.verdict.right"]
        assert "{flagged}" in found["ui.evaluate.verdict.anomaly"]
        assert "{metric}" in found["ui.evaluate.verdict.score"]
        assert "{shown}" in found["ui.evaluate.verdict.left_out"]


@needs_node
def test_the_verdict_says_how_many_images_kept_to_measure_were_left_out():
    shown = dom_run(
        MODULE,
        """
        const measure = { status: "measured", primary: "macro_f1", n: 127, accuracy: { value: 1 }, similar_to_example: 3 };
        return [mod.verdictOf({ number: 1, measure }).text, mod.verdictOf({ number: 1, measure: { status: "none", similar_to_example: 3 } })];
        """,
    )
    assert shown == ["ui.evaluate.verdict.right ui.evaluate.verdict.left_out", None]
