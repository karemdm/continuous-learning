import json
import re

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_a_detection_run_names_its_steps_and_where_it_stopped():
    names = "boxSteps, isBoxRun, boxRunLine"
    expression = (
        "[boxSteps({state: 'running', step: 'measuring'}).map((item) => item.state),"
        " boxSteps({state: 'done', step: 'writing'}).every((item) => item.state === 'done'),"
        " boxSteps({state: 'cancelled', step: 'finding'}).map((item) => item.state),"
        " isBoxRun({step: 'reading'}), isBoxRun({history: []}),"
        " boxRunLine({number: 1, measure: {status: 'none'}}, 'F').reserve,"
        " boxRunLine({number: 1, measure: {status: 'measured', n: {images: 3},"
        " map50: {value: 0.4, low: 0.3, high: 0.5}}}, 'F').reserve]"
    )
    running, done, cancelled, box, epochs, reserve, measured = node_json(
        ("components", "run-detail.js"), names, expression
    )
    assert running == ["done", "done", "current", "pending"] and done is True
    assert cancelled == ["done", "stopped", "pending", "pending"]
    assert (box, epochs, reserve, measured) == (True, False, True, False)


def test_a_run_log_names_a_deleted_version_instead_of_linking_it():
    detail = read_static("js", "components", "run-detail.js")
    assert "onOpenModel && hasModel(run.model)" in detail and "ui.models.run.version_deleted" in detail
    assert "hasVersion: (number) => info.models.some" in read_static("js", "pages", "models.js")


def test_a_detection_run_card_never_draws_the_epoch_and_loss_tiles():
    """A run of the type detection has the card of steps even before its first step."""
    assert 'run.type === "detection" || typeof run.step === "string"' in read_static(
        "js", "components", "run-detail.js"
    )


def test_a_fine_tuning_calls_its_split_the_checking_examples_and_says_they_are_not_the_measure():
    """One word for the examples set aside while it trains, never "validation"."""
    detail = read_static("js", "components", "run-detail.js")
    assert "...splitNote(run.split)" in detail and "ui.models.run.split_why" in detail
    assert 'family?.approach === "finetune" ? splitNote(run.split)' in read_static(
        "js", "components", "run-list.js"
    )
    assert "splitNote(card.split)" in read_static("js", "components", "version-card.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key, text in texts.items():
            if key.startswith(("ui.models.run.", "ui.models.chart.", "ui.models.card.")):
                words = re.sub(r"\{[^}]*\}", "", text).lower()  # the name of a parameter is not a word
                assert "validation" not in words and "validaç" not in words, key
        assert "measure" in texts["ui.models.run.split_why"] or "medir" in texts["ui.models.run.split_why"]


@needs_node
def test_a_segmentation_run_says_what_it_learned_and_measured_by_its_output():
    common = "number: 3, type: 'segmentation', counts: {instances: 40}, support: {n: 12}"
    measured = "measure: {status: 'measured', n: {images: 12}, miou: {value: 0.5, low: 0.4, high: 0.6}}"
    regions = f"{{{common}, output: 'region_probs', {measured}}}"
    objects = f"{{{common}, output: 'instance_masks', measure: {{status: 'none'}}}}"
    line, empty = node_json(
        ("components", "run-detail.js"),
        "boxRunLine",
        f"[boxRunLine({regions}, 'F'), boxRunLine({objects}, 'F')]",
    )
    assert line["reserve"] is False and "maskrun" in line["learned"] and "maskrun" in line["measured"]
    assert empty["reserve"] is True and "maskrun" in empty["learned"]


def test_a_version_and_a_run_show_the_warnings_kept_and_the_batch_used():
    """The cards say the warnings of a version in words, and the parameters the batch used."""
    detail = read_static("js", "components", "run-detail.js")
    assert "const used = run.params_used ?? {};" in detail and '"ui.models.param.used"' in detail
    assert detail.count("...warningNotes(run.warned)") == 2  # the run cards of Train
    assert "...warningNotes(card.warned)" in read_static("js", "components", "version-card.js")
    assert "...warningNotes(run.warned)" in read_static("js", "components", "run-list.js")


@needs_node
def test_the_warnings_kept_are_said_in_words_and_the_batch_used_is_next_to_the_asked_one():
    expression = (
        "[paramRows({params: {batch_size: 4, epochs: 3}, params_used: {batch_size: 2}}, undefined),"
        " paramRows({params: {batch_size: 4}}, undefined),"
        " warningTexts([{code: 'batch_reduced', params: {batch_size: 2, asked: 4}, count: 1},"
        " {code: 'bad_image', params: {}, count: 3}, {code: 'not_for_people', params: {}, count: 1}]),"
        " warningTexts(undefined)]"
    )
    used, asked, texts, none = node_json(
        ("components", "run-detail.js"), "paramRows, warningTexts", expression
    )
    assert used[0][0] == "batch_size" and used[0][1].startswith("ui.models.param.used")
    assert used[1] == ["epochs", "3"] and asked == [["batch_size", "4"]]
    assert len(texts) == 2 and texts[0].startswith("ui.models.warning.batch_reduced") and none == []


@needs_node
def test_the_epochs_tile_says_why_a_small_project_runs_more_epochs_than_asked():
    expression = (
        "[epochNote({state: 'running', params: {epochs: 2}}, 60),"
        " epochNote({state: 'done', params: {epochs: 2}}, 60),"
        " epochNote({state: 'running', params: {epochs: 20}}, 20),"
        " epochNote({state: 'done', params: {epochs: 20}}, 12),"
        " warningTexts([{code: 'epochs_extended', params: {asked: 2, epochs: 60, steps: 300}, count: 1}])]"
    )
    running, done, plain, finished, texts = node_json(
        ("components", "run-detail.js"), "epochNote, warningTexts", expression
    )
    assert running.startswith("ui.models.run.extended") and done.startswith("ui.models.run.extended")
    assert plain == "ui.models.run.at_most" and finished == ""
    assert len(texts) == 1 and texts[0].startswith("ui.models.warning.epochs_extended")
