# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.core.errors import texts

MODULE = ("components", "run-cells.js")


@needs_node
def test_a_run_row_says_its_measure_and_examples_in_words():
    names = "runName, measureCell, examplesCell, runReason, primaryOf"
    measured = "{state: 'done', model: 2, measure: {status: 'measured', primary: 'macro_f1', n: 240, macro_f1: {value: 0.82, low: 0.74, high: 0.89}}}"
    boxes = "{state: 'done', model: 3, measure: {status: 'measured', primary: 'map50', n: {images: 60, instances: 143}, map50: {value: 0.4, low: 0.3, high: 0.5}}}"
    expression = (
        f"[runName({{seq: 14}}), measureCell({measured}), measureCell({boxes}),"
        " measureCell({state: 'done', model: 2, measure: {status: 'not_enough_data'}}),"
        " measureCell({state: 'cancelled', model: null}), measureCell({state: 'done', model: 1, measure: null}),"
        " examplesCell({support: {images: 320}}), examplesCell({support: {images: 320, boxes: 1840}}), examplesCell({}),"
        " runReason({state: 'failed', error: 'interrupted'}), runReason({state: 'done'}),"
        f" primaryOf({boxes}.measure).key]"
    )
    result = node_json(MODULE, names, expression)
    name, classes, detect, short, cancelled, unmeasured, images, both, unknown = result[:9]
    interrupted, quiet, key = result[9:]
    assert name == "ui.models.runs.name"
    assert all(isinstance(text, str) for text in (classes, detect, short, unmeasured, images, both))
    assert cancelled == "–" and unknown == "–"
    assert quiet == "" and interrupted and key == "ui.evaluate.box.map"


@needs_node
def test_a_queued_learning_is_named_by_its_place_without_a_number():
    names = "runName, runReason, measureCell, examplesCell"
    expression = (
        "[runName({state: 'queued', seq: null}), runName({state: 'running', seq: 4}),"
        " runReason({state: 'queued'}), measureCell({state: 'queued'}), examplesCell({state: 'queued'})]"
    )
    queued, running, reason, measure, examples = node_json(MODULE, names, expression)
    assert queued == "ui.models.runs.queued_name" and running == "ui.models.runs.name"
    assert reason == "" and measure == "–" and examples == "–"


@needs_node
def test_a_run_with_no_measure_has_a_muted_dash_that_says_why_in_its_tooltip():
    shown = dom_run(
        MODULE,
        """
        const cell = (run) => { const td = mod.measureTd(run); return [td.className, td.getAttribute("title"), td.textContent]; };
        const measured = { state: "done", model: 2, measure: { status: "measured", primary: "macro_f1", n: 9, macro_f1: { value: 0.8, low: 0.7, high: 0.9 } } };
        const gone = { ...measured, model_exists: false };
        return [cell({ state: "done", model: 2, measure: null }), cell(measured), cell(gone), mod.isMeasured(measured), mod.isMeasured({ state: "done", model: 2 })];
        """,
    )
    assert shown[0] == ["num muted", "ui.models.runs.not_measured_why", "–"]
    assert shown[1] == ["num", None, "ui.models.runs.measure_cell"]
    assert shown[2] == [
        "num muted",
        "ui.models.runs.measure_gone_why",
        "–",
    ]  # its measure went with the version
    assert shown[3:] == [True, False]


@needs_node
def test_a_segmentation_run_with_no_measure_yet_is_named_by_what_its_family_answers_with():
    expression = (
        "[primaryOf(null, ['region_probs']).key, primaryOf(null, ['instance_masks']).key,"
        " primaryOf(null, ['image_scores']).key, primaryOf(null).key,"
        " primaryOf(null, ['region_probs']).estimate, primaryOf(null, ['boxes']).key,"
        " primaryOf(null, ['anomaly_maps']).key]"
    )
    keys = node_json(MODULE, "primaryOf", expression)
    assert keys == [
        "ui.evaluate.region.miou",
        "ui.evaluate.mask.map",
        "ui.evaluate.macro",
        "ui.evaluate.macro",
        None,
        "ui.evaluate.box.map",
        "ui.models.compare.auroc",  # an anomaly run never shows macro-F1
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
    keys = node_json(MODULE, "primaryOf, measureNoteKey", expression)
    assert keys == [
        "ui.evaluate.region.miou",
        "ui.evaluate.mask.map",
        "ui.evaluate.box.map",
        0.7,
        "ui.models.runs.measure_note_miou",
        "ui.models.runs.measure_note_map",
    ]
    for language in ("en", "pt"):
        assert "mIoU" in texts(language)["ui.models.runs.col_measure_miou"]
        assert "mIoU" in texts(language)["ui.models.runs.measure_note_miou"]
        assert "mAP50" not in texts(language)["ui.models.runs.measure_note_miou"]


@needs_node
def test_a_run_of_the_anomaly_type_shows_the_image_auroc_not_the_macro_f1():
    anomaly = "{status: 'measured', primary: 'auroc', n: 14, normal: 10, abnormal: 4, auroc: {value: 0.91, low: 0.7, high: 1.0}}"  # noqa: E501 (JavaScript)
    expression = f"[primaryOf({anomaly}), primaryOf({{status: 'not_enough_data'}}).key]"
    primary, other = node_json(MODULE, "primaryOf", expression)
    assert primary["key"] == "ui.models.compare.auroc" and primary["n"] == 14
    assert primary["estimate"]["value"] == 0.91
    assert other == "ui.evaluate.macro"


@needs_node
def test_the_note_under_a_measure_tile_gives_the_interval_and_n_without_the_value():
    measured = "{state: 'done', model: 2, measure: {status: 'measured', primary: 'macro_f1', n: 133, macro_f1: {value: 0.62, low: 0.52, high: 0.7}}}"
    expression = (
        f"[measureNote({measured}), measureNote({{state: 'done', model: 2, measure: {{status: 'not_enough_data'}}}}),"
        " measureNote({state: 'running', model: null})]"
    )
    interval, short, nothing = node_json(MODULE, "measureNote", expression)
    assert (
        interval == "ui.models.runs.interval_note" and short == "ui.models.runs.not_enough" and nothing == ""
    )


@needs_node
def test_a_multi_label_run_shows_its_plain_micro_f1_without_an_interval():
    sets = "{state: 'done', model: 3, measure: {status: 'measured', primary: 'macro_f1', multi_label: true, n: 40, micro_f1: 0.77, macro_f1: 0.7}}"
    expression = (
        f"[primaryOf({sets}.measure), measureCell({sets}), measureNote({sets}), measureNoteKey([{sets}])]"
    )
    primary, cell, note, key = node_json(
        MODULE, "primaryOf, measureCell, measureNote, measureNoteKey", expression
    )
    assert primary == {"estimate": {"value": 0.77}, "n": 40, "key": "ui.evaluate.multi.micro", "plain": True}
    assert (cell, note, key) == (
        "ui.models.runs.measure_cell_plain",
        "ui.models.runs.plain_note",
        "ui.models.runs.measure_note_multi",
    )


@needs_node
def test_a_paused_run_says_its_files_are_kept_to_go_on():
    expression = "[runReason({state: 'cancelled', resumable: true}), runReason({state: 'cancelled'})]"
    paused, plain = node_json(MODULE, "runReason", expression)
    assert paused == "ui.models.runs.paused_note" and plain != paused


@needs_node
def test_a_paused_training_says_resume_goes_on_from_its_last_complete_epoch():
    expression = (
        "[runReason({state: 'cancelled', resumable: true, kind: 'finetune', epochs: 3, history: []}),"
        " runReason({state: 'cancelled', resumable: true, kind: 'finetune', epochs: 3, history: [{}, {}, {}]})]"
    )
    first, last = node_json(MODULE, "runReason", expression)
    assert first == last == "ui.models.runs.paused_epochs_note"
