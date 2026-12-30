import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_learning_curve_of_boxes_reads_map50_against_boxes_per_class():
    card = (
        "{number: 2, family: 'f', support: {n: 10, per_class: {a: 30, b: 10}}, counts: {instances: 40},"
        " measure: {status: 'measured', primary: 'map50', n: {images: 50, instances: 120},"
        " map50: {value: 0.4, low: 0.3, high: 0.5}}}"
    )
    points = node_json(
        ("shell", "measure.js"),
        "curvePoints, isBoxMeasure",
        f"[curvePoints([{card}], 2), isBoxMeasure({{n: 3}})]",
    )
    (point,), plain = points
    assert point["x"] == 20 and point["value"] == 0.4 and point["current"] is True and plain is False
    assert (point["n"], point["left"], point["stale"], point["basis"]) == (50, 0, False, "50:0")


@needs_node
def test_the_learning_curve_of_a_multi_label_version_reads_its_micro_f1_with_no_interval():
    card = (
        "{number: 1, family: 'f', support: {n: 8, per_class: {a: 4, b: 4}},"
        " measure: {status: 'measured', multi_label: true, n: 30, micro_f1: 0.7, macro_f1: 0.6}}"
    )
    (point,) = node_json(("shell", "measure.js"), "curvePoints", f"curvePoints([{card}], 1)")
    assert (point["value"], point["low"], point["high"], point["x"]) == (0.7, 0.7, 0.7, 4)


@needs_node
def test_a_point_says_what_it_was_measured_on_and_a_stale_one_has_a_basis_of_its_own():
    cards = (
        "[{number: 1, support: {n: 4, per_class: {a: 2, b: 2}}, measure_not_comparable: ['roles'],"
        " measure: {status: 'measured', primary: 'macro_f1', n: 40, macro_f1: {value: 0.5, low: 0.4, high: 0.6}}},"  # noqa: E501 (JavaScript)
        " {number: 2, support: {n: 8, per_class: {a: 4, b: 4}}, measure: {status: 'measured', primary: 'macro_f1',"  # noqa: E501 (JavaScript)
        " n: 36, similar_to_example: 4, macro_f1: {value: 0.6, low: 0.5, high: 0.7}}}]"
    )
    points = node_json(("shell", "measure.js"), "curvePoints", f"curvePoints({cards}, 2)")
    assert [(p["n"], p["left"], p["stale"], p["basis"]) for p in points] == [
        (40, 0, True, "stale:1"),
        (36, 4, False, "36:4"),
    ]


@needs_node
def test_runs_versions_and_evaluate_count_the_levels_of_the_suggestions_the_same_way():
    # Evaluate said "every suggestion is Uncertain, Don't know: 0" while Runs said 8 Don't know
    expression = (
        "[levelCounts({n: 8, likely: 0, uncertain: 0, dont_know: 8}),"
        " levelCounts({boxes: 50, likely: 0, uncertain: 46}), levelCounts(null)]"
    )
    kept, boxes, none = node_json(("shell", "measure.js"), "levelCounts", expression)
    assert kept == {"likely": 0, "uncertain": 0, "dontKnow": 8}
    assert boxes == {"likely": 0, "uncertain": 46, "dontKnow": 4} and none["dontKnow"] == 0


@needs_node
def test_a_version_that_made_no_suggestion_has_no_line_of_levels():
    # every image labeled or kept to measure: "Suggestions (Likely: 0 · Uncertain: 0 · Don't know: 0)"
    expression = (
        "[suggestionsLine({n: 0, likely: 0, uncertain: 0, dont_know: 0}), suggestionsLine(null),"
        " suggestionsLine({n: 2}), suggestionsLine({n: 2, boxes: 30}), suggestionsLine({n: 2, masks: 3})]"
    )
    empty, none, two, boxes, masks = node_json(("shell", "measure.js"), "suggestionsLine", expression)
    assert empty == "" and none == "" and two == "ui.models.runs.levels"
    assert boxes == "ui.models.runs.levels_boxes" and masks == "ui.models.runs.levels_masks"


@needs_node
def test_a_number_is_written_with_its_interval_and_a_missing_one_with_a_dash():
    expression = (
        "[rangeText({value: 0.9123, low: 0.8601, high: 0.9402}), rangeText(null), signedRange({value: 0.04, low: -0.01, high: 0.07}),"  # noqa: E501 (JavaScript)
        " measureStatus({status: 'measured'}), measureStatus(undefined), classesBelowFloor([{class: 'a', n: 4}, {class: 'b', n: 12}], 10)]"  # noqa: E501 (JavaScript)
    )
    names = "rangeText, signedRange, measureStatus, classesBelowFloor"
    ranged, dash, signed, status, none, below = node_json(("shell", "measure.js"), names, expression)
    assert ranged == "0.91 (0.86–0.94)" and dash == "–"
    assert signed == "ui.models.compare.signed_range"  # words between the bounds, from the texts
    assert status == "measured" and none == "none" and below == ["a"]


@needs_node
def test_images_kept_but_none_scored_is_told_apart_from_no_images_kept():
    expression = (
        "[isUnscored({status: 'none', n: {images: 2, pixels: 0}}), isUnscored({status: 'none'}),"
        " isUnscored({status: 'none', n: {images: 0}}), isUnscored({status: 'measured', n: {images: 2}})]"
    )
    assert node_json(("shell", "measure.js"), "isUnscored", expression) == [True, False, False, False]


@needs_node
def test_a_version_that_learned_from_every_image_kept_to_measure_says_so_instead_of_none_kept():
    gone = "{status: 'none', n: {images: 0}, similar_to_example: 3}"
    expression = (
        f"[allLeftOut({gone}), allLeftOut({{status: 'none'}}),"
        " allLeftOut({status: 'measured', similar_to_example: 2}),"
        f" allLeftOut(undefined), noMeasureText({gone}, 'ui.models.measure.none'),"
        " noMeasureText({status: 'none'}, 'ui.models.measure.none')]"
    )
    found = node_json(("shell", "measure.js"), "allLeftOut, noMeasureText", expression)
    assert found == [True, False, False, False, "ui.evaluate.all_left_out", "ui.models.measure.none"]


@needs_node
def test_the_learning_curve_uses_only_measured_versions_ordered_by_examples_per_class():
    cards = (
        "[{number: 1, support: {n: 120, per_class: {a: 60, b: 60}}, measure: {status: 'measured', macro_f1: {value: 0.6, low: 0.5, high: 0.7}}},"  # noqa: E501 (JavaScript)
        " {number: 2, support: {n: 40, per_class: {a: 20, b: 20}}, measure: {status: 'measured', macro_f1: {value: 0.4, low: 0.3, high: 0.5}}},"  # noqa: E501 (JavaScript)
        " {number: 3, support: {n: 40, per_class: {a: 20, b: 20}}, measure: {status: 'not_enough_data'}},"
        " {number: 4, support: {n: 10, per_class: {a: 5, b: 5}}}]"
    )
    expression = f"[curvePoints({cards}, 1).map((point) => [point.number, point.x, point.current]), examplesPerClass({{support: {{n: 0, per_class: {{}}}}}})]"  # noqa: E501 (JavaScript)
    points, empty = node_json(("shell", "measure.js"), "curvePoints, examplesPerClass", expression)  # noqa: E501
    assert points == [[2, 20, False], [1, 60, True]]
    assert empty == 0


@needs_node
def test_the_learning_curve_of_an_anomaly_version_is_its_image_auroc():
    auroc = "{value: 0.9, low: 0.8, high: 1}"
    support = "{n: 10, per_class: {a: 8, b: 2}}"
    cards = f"[{{number: 1, support: {support}, measure: {{status: 'measured', primary: 'auroc', auroc: {auroc}}}}}]"  # noqa: E501 (JavaScript)
    expression = f"curvePoints({cards}, 1).map((point) => [point.number, point.value, point.low, point.high])"
    points = node_json(("shell", "measure.js"), "curvePoints", expression)
    assert points == [[1, 0.9, 0.8, 1]]  # not NaN: the measure of the type has no macro_f1
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "AUROC" in texts["ui.evaluate.curve.anomaly_title"]


@needs_node
def test_the_confusion_matrix_rows_add_up_and_empty_rows_have_no_share():
    confusion = "{classes: ['a', 'b', 'c'], counts: [[18, 2, 0], [1, 14, 0], [0, 0, 0]]}"
    expression = f"confusionRows({confusion}).map((row) => [row.truth, row.total, row.cells.map((cell) => [cell.count, cell.share, cell.right])])"  # noqa: E501 (JavaScript)
    rows = node_json(("shell", "measure.js"), "confusionRows", expression)  # noqa: E501
    assert [row[1] for row in rows] == [20, 15, 0]
    assert rows[0][2][0] == [18, 0.9, True] and rows[0][2][1] == [2, 0.1, False]
    assert rows[2][2] == [[0, 0, False], [0, 0, False], [0, 0, True]]


@needs_node
def test_the_anomaly_card_says_how_the_threshold_was_chosen_and_when_no_answer_is_likely():
    expression = (
        "(() => { const n = anomalyLevelNotes; const key = (items) => items.map((x) => x.split(' ')[0]);"
        " return [n(null), key(n({threshold: null, normal_images: 3})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: 0.4})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: null, missing_images: {defect: 22}})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: null})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: 0.4, separation: {status: 'overlap'}})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: 0.4,"
        " separation: {status: 'separated'}}))]; })()"
    )
    found = node_json(("shell", "measure.js"), "anomalyLevelNotes", expression)
    assert found[0] == []
    assert found[1] == ["ui.models.card.anomaly_no_threshold"]
    assert found[2] == ["ui.models.card.anomaly_threshold"]
    assert found[3] == ["ui.models.card.anomaly_threshold", "ui.models.card.anomaly_no_likely_missing"]
    assert found[4] == ["ui.models.card.anomaly_threshold", "ui.models.card.anomaly_no_likely"]
    assert found[5] == ["ui.models.card.anomaly_threshold", "ui.models.card.anomaly_overlap"]
    assert found[6] == ["ui.models.card.anomaly_threshold"]


@needs_node
def test_a_block_that_measured_other_images_than_the_card_says_so():
    expression = (
        "[setDiffersText({n: 101}, 133), setDiffersText({n: 101}, 101),"
        " setDiffersText({n: {images: 31}}, 40), setDiffersText(null, 4),"
        " setDiffersText({n: 130}, 120, ['roles']),"
        " changedSinceText({measure_not_comparable: ['roles', 'exclusions']}), changedSinceText({})]"
    )
    found = node_json(("shell", "measure.js"), "changedSinceText, setDiffersText", expression)
    # the older-version reason only when nothing changed since; a role change is named as the cause
    assert found == [
        "ui.evaluate.set_differs",
        "",
        "",
        "",
        "ui.evaluate.set_changed",
        "ui.evaluate.changed.roles ui.evaluate.changed.exclusions",
        "",
    ]


@needs_node
def test_images_left_out_as_near_duplicates_are_not_counted_as_kept_since_the_version_learned():
    measure = (
        "{status: 'not_enough_data', n: 98, similar_to_example: 2, without_embedding: 0, floor: 10,"
        " classes: [{class: 'a', n: 9}, {class: 'b', n: 10}]}"
    )
    expression = (
        f"[keptSince({measure}, 100), keptSince({measure}, 101),"
        f" shortByNearCopies({measure}, {{a: 10, b: 10}}), shortByNearCopies({measure}, {{a: 9, b: 10}}),"
        " shortByNearCopies({status: 'not_enough_data', n: 9, floor: 10,"
        " classes: [{class: 'a', n: 9}]}, {a: 10})]"
    )
    found = node_json(("shell", "measure.js"), "keptSince, shortByNearCopies", expression)
    assert found == [False, True, ["a"], [], []]


@needs_node
def test_a_measure_says_how_many_more_images_each_class_needs_to_reach_the_floor():
    classes = "{floor: 10, classes: [{class: 'a', n: 8}, {class: 'b', n: 10}, {class: 'c', instances: 7}]}"
    sides = "{floor: 10, normal: 12, abnormal: 4}"
    calls = [
        f"missingText({classes}, {{a: 'Defect'}})",
        f"missingText({sides}, {{}})",
        "missingText({floor: 10}, {})",
    ]
    expression = f"[{', '.join(calls)}]"
    found = node_json(("shell", "measure.js"), "missingText", expression)
    assert found[0].count("ui.evaluate.next.missing_") == 2
    assert "ui.evaluate.next.missing_defect" in found[1]
    assert found[2] == ""


@needs_node
def test_an_anomaly_measure_counts_the_images_it_did_not_score_once_as_kept_when_it_learned():
    # its `without_score` already holds the ones left out as nearly the same as an example
    measure = "{status: 'measured', n: 6, similar_to_example: 2, without_score: 3}"
    expression = f"[keptSince({measure}, 9), keptSince({measure}, 10)]"
    found = node_json(("shell", "measure.js"), "keptSince", expression)
    assert found == [False, True]


@needs_node
def test_the_sections_built_on_the_measure_wait_in_one_line_while_it_has_no_number():
    found = node_json(
        ("shell", "measure.js"),
        "waitingKey",
        "[waitingKey({status: 'measured'}, 'x'), waitingKey({status: 'not_enough_data'}, 'x'),"
        " waitingKey(undefined, 'x')]",
    )
    assert found == [None, "ui.evaluate.waits_for_measure", "x"]


@needs_node
def test_a_version_is_clearly_better_only_with_its_whole_interval_above_on_the_same_images():
    cards = (
        "[{number: 3, measure: {status: 'measured', primary: 'macro_f1', n: 36, macro_f1: {value: 0.5, low: 0.4, high: 0.6}}},"  # noqa: E501 (JavaScript)
        " {number: 2, measure: {status: 'measured', primary: 'macro_f1', n: 36, macro_f1: {value: 0.9, low: 0.8, high: 1}}},"  # noqa: E501 (JavaScript)
        " {number: 1, measure: {status: 'measured', primary: 'macro_f1', n: 36, macro_f1: {value: 0.7, low: 0.55, high: 0.8}}},"  # noqa: E501 (JavaScript)
        " {number: 4, measure: {status: 'measured', primary: 'macro_f1', n: 20, macro_f1: {value: 1, low: 0.9, high: 1}}},"  # noqa: E501 (JavaScript)
        " {number: 5, measure_not_comparable: ['roles'], measure: {status: 'measured', primary: 'macro_f1', n: 36,"  # noqa: E501 (JavaScript)
        " macro_f1: {value: 1, low: 0.95, high: 1}}}]"
    )
    expression = f"[betterVersion({cards}, 3), betterVersion({cards}, 2), betterVersion({cards}, 9), betterVersion({cards}, null)]"  # noqa: E501 (JavaScript)
    better, best, missing, none = node_json(("shell", "measure.js"), "betterVersion", expression)
    # m1 overlaps m3, m4 was measured on other images and m5 before they changed: only m2 is clearly better
    assert better == {"number": 2, "value": 0.9, "own": 0.5}
    assert best is None and missing is None and none is None
