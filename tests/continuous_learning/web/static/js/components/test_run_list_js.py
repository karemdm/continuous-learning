import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_keys_move_the_selection_and_show_more_merges_the_pages_once():
    expression = (
        "[moveSelection(3, 0, 'ArrowDown'), moveSelection(3, 0, 'ArrowUp'), moveSelection(3, 1, 'End'),"
        " moveSelection(0, 0, 'Home'), mergeRuns([{job: 'j2'}, {job: 'j1'}], [{job: 'j1'}, {job: 'j0'}]).map((run) => run.job)]"  # noqa: E501 (JavaScript)
    )
    down, up, end, none, merged = node_json(
        ("components", "run-list.js"), "moveSelection, mergeRuns", expression
    )
    assert (down, up, end, none) == (1, 0, 2, None)
    assert merged == ["j2", "j1", "j0"]


@needs_node
def test_a_queued_learning_keeps_the_feed_reading():
    going = node_json(
        ("components", "runs-feed.js"),
        "isGoing",
        "['queued', 'running', 'done', 'cancelled'].map((state) => isGoing({state}))",
    )
    assert going == [True, True, False, False]


def test_the_phone_card_of_a_run_says_its_family_and_size():
    runs = read_static("js", "components", "run-list.js")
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
    assert 'key !== "measure" || showMeasure' in script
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
    """Clicking a run name selects it and brings its card into view with the focus on its title."""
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
    assert "text: t(measureNoteKey(runs))" in script
    for language in ("en", "pt"):
        assert "mAP50" in texts(language)["ui.models.runs.col_measure_map"]
        assert "macro-F1" not in texts(language)["ui.models.runs.measure_note_map"]
        assert "AUROC" in texts(language)["ui.models.runs.measure_note_auroc"]
        assert "macro-F1" not in texts(language)["ui.models.runs.measure_note_auroc"]


def test_a_run_names_its_network_by_its_label_and_a_manual_run_says_who_started_it():
    runs = read_static("js", "components", "run-list.js")
    assert "backboneText(card.extractor, family)" in runs
    assert "card.extractor.component, card.extractor.variant" not in runs
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.models.runs.origin.train"] != "Manual"
