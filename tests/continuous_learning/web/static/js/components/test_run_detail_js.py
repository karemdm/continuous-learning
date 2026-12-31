# ruff: noqa: E501 (lines of JavaScript)
import json
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "run-detail.js")


@needs_node
def test_a_detection_run_names_its_steps_and_where_it_stopped():
    names = "boxSteps, isBoxRun, boxRunLine"
    expression = (
        "[boxSteps({state: 'running', step: 'measuring'}).map((item) => item.state),"
        " boxSteps({state: 'done', step: 'writing'}).every((item) => item.state === 'done'),"
        " boxSteps({state: 'cancelled', step: 'finding'}).map((item) => item.state),"
        " isBoxRun({step: 'reading'}), isBoxRun({history: []}),"
        " isBoxRun({type: 'segmentation', step: 'writing', history: [{epoch: 1}]}, {approach: 'finetune'}),"
        " boxRunLine({number: 1, measure: {status: 'none'}}, 'F').reserve,"
        " boxRunLine({number: 1, measure: {status: 'measured', n: {images: 3},"
        " map50: {value: 0.4, low: 0.3, high: 0.5}}}, 'F').reserve]"
    )
    running, done, cancelled, box, epochs, tuning, reserve, measured = node_json(
        ("components", "run-detail.js"), names, expression
    )
    assert running == ["done", "done", "current", "pending"] and done is True
    assert cancelled == ["done", "stopped", "pending", "pending"]
    assert (box, epochs, tuning, reserve, measured) == (True, False, False, True, False)


DRAW = """
const run = (extra = {}) => ({ state: "done", type: "classification", family: "f", variant: "s", history: [], params: { epochs: 3 }, model: 3, started: 1700000000, ...extra });
const draw = (found, options = {}) => mod.drawRunDetail(found, { family: undefined, now: 1700000100000, view: { open: false }, stopping: false, onCancel: null, ...options });
const count = (card, selector) => card.querySelectorAll(selector).length;
"""


@needs_node
def test_a_run_that_ended_says_how_long_it_ran_in_both_card_shapes():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const times = { started: "2026-01-01T10:00:00+00:00", finished: "2026-01-01T10:12:00+00:00" };
        const facts = (found) => draw(found).querySelector(".facts").textContent;
        const shapes = [{}, { type: "detection", step: "finding" }];
        return shapes.map((extra) => [facts(run({ ...extra, ...times })), facts(run({ ...extra, ...times, state: "running" })), facts(run(extra))]);
        """,
    )
    for ended, running, unknown in shown:
        assert "ui.models.run.duration12 min" in ended
        assert "ui.models.run.duration" not in running + unknown


@needs_node
def test_a_run_log_names_a_deleted_version_instead_of_linking_it():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const opened = [];
        const options = (exists) => ({ onOpenModel: (number) => opened.push(number), hasModel: () => exists });
        const shapes = [{}, { type: "detection", step: "finding" }];
        const cards = shapes.map((extra) => [draw(run(extra), options(true)), draw(run(extra), options(false))]);
        cards.forEach(([linked]) => linked.querySelector(".facts button").click());
        return { opened, buttons: cards.map(([linked, gone]) => [count(linked, ".facts button"), count(gone, ".facts button"), gone.querySelector(".facts").textContent.includes("ui.models.run.version_deleted")]) };
        """,
    )
    assert shown["opened"] == [3, 3]
    assert shown["buttons"] == [[1, 0, True], [1, 0, True]]


@needs_node
def test_a_detection_run_card_never_draws_the_epoch_and_loss_tiles():
    """A run of the type detection has the card of steps even before its first step."""
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const cards = [run({ type: "detection", state: "running" }), run({ step: "reading", state: "running" }), run({ state: "running" })];
        return cards.map((found) => [count(draw(found), ".box-steps"), count(draw(found), ".metrics")]);
        """,
    )
    assert shown == [[1, 0], [1, 0], [0, 1]]


@needs_node
def test_a_detection_fine_tuning_has_the_card_of_epochs_with_its_curves():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const tune = { approach: "finetune", name: { en: "Fine-tuning" }, variants: [] };
        const history = [{ epoch: 1, loss: 0.5, map50: 0.2 }];
        const cards = [draw(run({ type: "detection", state: "running" }), { family: tune }), draw(run({ type: "detection", state: "running", history }))];
        return cards.map((card) => [count(card, ".box-steps"), count(card, ".metrics")]);
        """,
    )
    assert shown == [[0, 1], [0, 1]]


@needs_node
def test_a_run_names_its_size_once_and_a_run_by_example_says_how_far_it_is():
    names = "runTitle, boxProgress"
    family = "{name: {en: 'Fine-tuning (DINOv2)'}, variants: [{id: 'b', label: 'ViT-B/14'}]}"
    probe = "{name: {en: 'Linear probe'}, variants: [{id: 's', label: 'ViT-S/14'}]}"
    running = "{state: 'running', progress: {done: 2, total: 31, phase: 'predict'}, eta_seconds: 1818}"
    expression = (
        f"[runTitle({{family: 'f', variant: 'b'}}, {family}), runTitle({{family: 'p', variant: 's'}}, {probe}),"
        f" boxProgress({running}), boxProgress({{state: 'running', progress: {{done: 0, total: 0}}}}),"
        " boxProgress({state: 'done', progress: {done: 31, total: 31}})]"
    )
    tuned, probed, counted, unknown, done = node_json(MODULE, names, expression)
    assert tuned == "Fine-tuning (DINOv2) · ViT-B/14" and probed == "Linear probe · ViT-S/14"
    assert counted == "ui.models.boxrun.count · ui.models.run.left" and unknown == "" and done == ""


@needs_node
def test_a_fine_tuning_calls_its_split_the_validation_examples_and_says_they_are_not_the_measure():
    """One word for the examples set aside while it trains, never the word of Check labels."""
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const split = { train: 8, validation: 2 };
        return [count(draw(run({ split })), ".run-split-note"), count(draw(run()), ".run-split-note")];
        """,
    )
    assert shown == [1, 0]
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key, text in texts.items():
            if key.startswith(("ui.models.run.", "ui.models.chart.", "ui.models.card.")):
                words = re.sub(r"\{[^}]*\}", "", text).lower()  # the name of a parameter is not a word
                assert not re.search(r"\bcheck(ing)?\b|conferên", words), key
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


@needs_node
def test_a_run_card_shows_the_warnings_kept_and_the_batch_used_in_both_shapes():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const warned = [{ code: "batch_reduced", params: { batch_size: 2, asked: 4 }, count: 1 }];
        const extra = { warned, params: { batch_size: 4 }, params_used: { batch_size: 2 } };
        return [run(extra), run({ ...extra, type: "detection", step: "finding" })].map((found) => {
          const card = draw(found);
          const rows = card.querySelectorAll(".run-params dd").map((cell) => cell.textContent);
          return [count(card, ".run-warning"), rows];
        });
        """,
    )
    assert [count for count, _ in shown] == [1, 1]
    assert all(rows[0].startswith("ui.models.param.used") for _, rows in shown)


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


@needs_node
def test_a_tile_can_explain_its_label_in_a_tooltip():
    shown = dom_run(
        MODULE,
        "return [mod.tile('Score', '0.9', '', 'plain words'), mod.tile('Score', '0.9')].map((item) => item.querySelector('.metric-label').getAttribute('title'));",
    )
    assert shown == ["plain words", None]


@needs_node
def test_a_run_says_the_weights_in_mb_while_they_download_and_that_the_model_loads_after():
    downloading = (
        "{state: 'running', progress: {done: 45000000, total: 156008466, unit: 'bytes', phase: 'download'}}"
    )
    loaded = (
        "{state: 'running', progress: {done: 156008466, total: 156008466, unit: 'bytes', phase: 'download'}}"
    )
    expression = f"[boxProgress({downloading}), boxProgress({loaded})]"
    during, after = node_json(MODULE, "boxProgress", expression)
    assert during == "ui.activity.phase.download: ui.learn.download.megabytes"
    assert after == "ui.learn.phase.loading"


@needs_node
def test_a_run_that_trains_counts_batches_not_images():
    training = "{state: 'running', progress: {done: 10, total: 300, unit: 'batches', phase: 'train'}}"
    (shown,) = node_json(MODULE, "boxProgress", f"[boxProgress({training})]")
    assert shown == "ui.models.boxrun.batches"


@needs_node
def test_a_run_by_examples_that_still_reads_its_examples_is_at_the_reading_step():
    names = "boxSteps"
    expression = (
        "[boxSteps({state: 'running', step: 'finding', progress: {phase: 'embeddings'}}).map((item) => item.state),"
        " boxSteps({state: 'running', step: 'finding', progress: {phase: 'masks'}}).map((item) => item.state)]"
    )
    reading, finding = node_json(("components", "run-detail.js"), names, expression)
    assert reading == ["current", "pending", "pending", "pending"]
    assert finding == ["done", "current", "pending", "pending"]


@needs_node
def test_a_training_that_went_on_says_it_resumed_from_the_epochs_it_kept():
    shown = dom_run(
        MODULE,
        """
        const note = (extra) => mod.restartedNote({ state: "running", resumed: 1, epochs: 6, ...extra })[0].textContent;
        return [note({ kept_epochs: 2, history: [{}, {}, {}] }), note({ history: [{}, {}] }),
          note({ kept_epochs: 0, history: [{}] }), note({ history: [], progress: { kept: 4, total: 9 } }),
          mod.restartedNote({ state: "running", resumed: 0, kept_epochs: 2 }).length];
        """,
    )
    assert shown == [
        "ui.models.run.resumed_epochs",
        "ui.models.run.resumed_epochs",  # before its first batch says how many it kept
        "ui.models.run.restarted",  # it started again from the first epoch
        "ui.models.run.resumed",  # a step that kept what the earlier attempt did
        0,
    ]


@needs_node
def test_a_training_paused_again_after_it_went_on_never_says_it_started_again():
    shown = dom_run(
        MODULE,
        """
        const note = (extra) => mod.restartedNote({ resumed: 1, epochs: 12, ...extra })[0].textContent;
        const five = [1, 2, 3, 4, 5].map((epoch) => ({ epoch }));
        return [note({ state: "cancelled", kept_epochs: 2, history: five }), note({ state: "failed", history: five }),
          note({ state: "done", kept_epochs: 0, history: five })];
        """,
    )
    assert shown == [
        "ui.models.run.resumed_epochs_ended",  # it went on from epoch 3, then paused again
        "ui.models.run.restarted_ended",  # its history alone does not say what it kept
        "ui.models.run.restarted_ended",
    ]


@needs_node
def test_an_anomaly_learning_that_scores_the_images_is_at_the_scoring_step_not_the_measuring_one():
    names = "boxSteps"
    expression = (
        "[boxSteps({type: 'anomaly', kind: 'memory', state: 'running', step: 'measuring', progress: {phase: 'score'}}).map((item) => [item.step, item.state]),"
        " boxSteps({type: 'anomaly', kind: 'memory', state: 'running', step: 'measuring', progress: {phase: 'measure'}}).map((item) => item.state),"
        " boxSteps({type: 'classification', kind: 'memory', state: 'running', step: 'measuring', progress: {phase: 'score'}}).map((item) => item.step)]"
    )
    scoring, measuring, other = node_json(("components", "run-detail.js"), names, expression)
    assert scoring == [
        ["reading", "done"],
        ["learning", "done"],
        ["scoring", "current"],
        ["measuring", "pending"],
        ["writing", "pending"],
    ]
    assert measuring == [
        "done",
        "done",
        "done",
        "current",
        "pending",
    ]  # only its phase "measure" is measuring
    assert other == ["reading", "learning", "measuring", "writing"]  # the other types have no scoring step
