import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_a_run_row_says_its_measure_and_examples_in_words():
    names = "runName, measureCell, examplesCell, moveSelection, runReason, mergeRuns, primaryOf"
    measured = "{state: 'done', model: 2, measure: {status: 'measured', primary: 'macro_f1', n: 240, macro_f1: {value: 0.82, low: 0.74, high: 0.89}}}"  # noqa: E501 (JavaScript)
    boxes = "{state: 'done', model: 3, measure: {status: 'measured', primary: 'map50', n: {images: 60, instances: 143}, map50: {value: 0.4, low: 0.3, high: 0.5}}}"  # noqa: E501 (JavaScript)
    expression = (
        f"[runName({{seq: 14}}), measureCell({measured}), measureCell({boxes}),"
        " measureCell({state: 'done', model: 2, measure: {status: 'not_enough_data'}}),"
        " measureCell({state: 'cancelled', model: null}), measureCell({state: 'done', model: 1, measure: null}),"  # noqa: E501 (JavaScript)
        " examplesCell({support: {images: 320}}), examplesCell({support: {images: 320, boxes: 1840}}), examplesCell({}),"  # noqa: E501 (JavaScript)
        " moveSelection(3, 0, 'ArrowDown'), moveSelection(3, 0, 'ArrowUp'), moveSelection(3, 1, 'End'),"
        " moveSelection(0, 0, 'Home'), runReason({state: 'failed', error: 'interrupted'}), runReason({state: 'done'}),"  # noqa: E501 (JavaScript)
        " mergeRuns([{job: 'j2'}, {job: 'j1'}], [{job: 'j1'}, {job: 'j0'}]).map((run) => run.job),"
        f" primaryOf({boxes}.measure).key]"
    )
    result = node_json(("components", "run-list.js"), names, expression)
    name, classes, detect, short, cancelled, unmeasured, images, both, unknown = result[:9]
    down, up, end, none, interrupted, quiet, merged, key = result[9:]
    assert name == "ui.models.runs.name" or "14" in name
    assert all(isinstance(text, str) for text in (classes, detect, short, unmeasured, images, both))
    assert cancelled == "–" and unknown == "–"
    assert (down, up, end, none) == (1, 0, 2, None) and quiet == "" and interrupted
    assert merged == ["j2", "j1", "j0"] and key == "ui.evaluate.box.map"


@needs_node
def test_a_queued_learning_is_named_without_a_number_and_keeps_the_feed_reading():
    names = "runName, runReason, measureCell, examplesCell"
    expression = (
        "[runName({state: 'queued', seq: null}), runName({state: 'running', seq: 4}),"
        " runReason({state: 'queued'}), measureCell({state: 'queued'}), examplesCell({state: 'queued'})]"
    )
    queued, running, reason, measure, examples = node_json(("components", "run-list.js"), names, expression)
    assert queued == "ui.models.runs.queued_name" and running != queued
    assert reason == "" and measure == "–" and examples == "–"
    going = node_json(
        ("components", "runs-feed.js"),
        "isGoing",
        "['queued', 'running', 'done', 'cancelled'].map((state) => isGoing({state}))",
    )
    assert going == [True, True, False, False]


def test_a_queued_learning_is_named_by_its_place_and_its_phone_card_says_the_size():
    runs = read_static("js", "components", "run-list.js")
    assert 't("ui.models.runs.queued_name", { place: run.place ?? 1 })' in runs
    assert 'el("span", { class: "muted", text: familyText(s.ctx, run) })' in runs  # family and size


def test_a_queued_learning_can_be_removed_from_the_runs_and_the_train_card():
    runs = read_static("js", "components", "run-list.js")
    assert '["running", "queued"].includes(run.state)' in runs and "ui.models.run.remove_queue" in runs
    assert 't("ui.models.runs.queued_note")' in runs
    train = read_static("js", "components", "train-panel.js")
    assert 'item.state !== "queued"' in train  # no run card for a training that has not started
    assert "ui.models.run.remove_queue" in train and "ui.models.train.removed" in train
    assert 'queued: "ui.models.state.queued"' in read_static("js", "components", "run-detail.js")


def test_runs_hide_the_measure_column_until_a_run_has_a_measure_and_links_are_underlined_on_hover_only():
    script = read_static("js", "components", "run-list.js")
    assert "const showMeasure = runs.some(isMeasured);" in script
    assert 'key !== "measure" || showMeasure' in script and "ui.models.runs.not_measured_why" in script
    css = read_static("css", "models.css")
    assert ".run-history-table .btn-link, .versions-table .btn-link { text-decoration: none; }" in css
    assert "max-inline-size: 200px" in css
    for language in ("en", "pt"):
        assert "ui.models.runs.not_measured_why" in texts(language)


def test_a_run_that_started_on_its_own_names_the_setting_and_has_no_auto_chip():
    runs = read_static("js", "components", "run-list.js")
    assert 'run.origin === "auto" ? t("ui.learn.auto.title")' in runs
    assert "run-auto" not in runs and "ui.models.runs.origin.auto" not in runs


def test_the_name_of_a_run_opens_its_card():
    """Clicking a run name selects it and brings its card into view with the focus on its title (#1296)."""
    runs = read_static("js", "components", "run-list.js")
    assert "text: runName(run), onclick: () => showCard(s, run.job) });" in runs
    show = runs.split("function showCard(s, job) {")[1].split("\n}")[0]
    assert "select(s, job);" in show and "title.focus({ preventScroll: true });" in show
    assert 'title.scrollIntoView({ block: "start", behavior: reducedMotion() ? "auto" : "smooth" });' in show


def test_the_runs_table_has_seven_columns_and_names_map50_for_boxes():
    """The origin lives in the card, the time a run took is not shown; the start is only a day."""
    script = read_static("js", "components", "run-list.js")
    assert "col_duration" not in script and '["duration"' not in script and '["origin"' not in script
    assert "formatDay(" in script and "ui.models.runs.col_measure_map" in script
    assert 'return "ui.models.runs.measure_note_map"' in script and "text: t(measureNoteKey(runs))" in script
    for language in ("en", "pt"):
        assert "mAP50" in texts(language)["ui.models.runs.col_measure_map"]
        assert "macro-F1" not in texts(language)["ui.models.runs.measure_note_map"]
        assert "AUROC" in texts(language)["ui.models.runs.measure_note_auroc"]
        assert "macro-F1" not in texts(language)["ui.models.runs.measure_note_auroc"]


@needs_node
def test_a_segmentation_run_with_no_measure_yet_is_named_by_what_its_family_answers_with():
    expression = (
        "[primaryOf(null, ['region_probs']).key, primaryOf(null, ['instance_masks']).key,"
        " primaryOf(null, ['image_scores']).key, primaryOf(null).key,"
        " primaryOf(null, ['region_probs']).estimate, primaryOf(null, ['boxes']).key]"
    )
    keys = node_json(("components", "run-list.js"), "primaryOf", expression)
    assert keys == [
        "ui.evaluate.region.miou",
        "ui.evaluate.mask.map",
        "ui.evaluate.macro",
        "ui.evaluate.macro",
        None,
        "ui.evaluate.box.map",
    ]


@needs_node
def test_a_segmentation_run_names_its_own_measure_in_the_tile_the_note_and_the_column():
    regions = "{status: 'none', primary: 'miou', output: 'region_probs', n: {images: 8}}"
    masks = "{status: 'measured', primary: 'map50', output: 'instance_masks', n: {images: 8}, map50: {value: 0.5}}"  # noqa: E501 (JavaScript)
    boxes = "{status: 'none', primary: 'map50', n: {images: 8}}"
    measured = (
        "{status: 'measured', primary: 'miou', output: 'region_probs', n: {images: 8}, miou: {value: 0.7}}"  # noqa: E501 (JavaScript)
    )
    expression = (
        f"[primaryOf({regions}).key, primaryOf({masks}).key, primaryOf({boxes}).key,"
        f" primaryOf({measured}).estimate.value,"
        f" measureNoteKey([{{measure: {regions}}}]), measureNoteKey([{{measure: {masks}}}])]"
    )
    keys = node_json(("components", "run-list.js"), "primaryOf, measureNoteKey", expression)
    assert keys == [
        "ui.evaluate.region.miou",
        "ui.evaluate.mask.map",
        "ui.evaluate.box.map",
        0.7,
        "ui.models.runs.measure_note_miou",
        "ui.models.runs.measure_note_map",
    ]
    assert "ui.models.runs.col_measure_miou" in read_static("js", "components", "run-list.js")
    for language in ("en", "pt"):
        assert "mIoU" in texts(language)["ui.models.runs.col_measure_miou"]
        assert "mIoU" in texts(language)["ui.models.runs.measure_note_miou"]
        assert "mAP50" not in texts(language)["ui.models.runs.measure_note_miou"]


@needs_node
def test_a_run_of_the_anomaly_type_shows_the_image_auroc_not_the_macro_f1():
    anomaly = "{status: 'measured', primary: 'auroc', n: 14, normal: 10, abnormal: 4, auroc: {value: 0.91, low: 0.7, high: 1.0}}"  # noqa: E501 (JavaScript)
    expression = f"[primaryOf({anomaly}), primaryOf({{status: 'not_enough_data'}}).key]"
    primary, other = node_json(("components", "run-list.js"), "primaryOf", expression)
    assert primary["key"] == "ui.models.compare.auroc" and primary["n"] == 14
    assert primary["estimate"]["value"] == 0.91
    assert other == "ui.evaluate.macro"


def test_a_run_names_its_network_by_its_label_and_a_manual_run_says_who_started_it():
    runs = read_static("js", "components", "run-list.js")
    assert "backboneText(card.extractor, family)" in runs
    assert "card.extractor.component, card.extractor.variant" not in runs
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.models.runs.origin.train"] != "Manual"
