import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_data_page, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_the_models_scripts_call_the_routes_of_the_type_and_never_write_a_label():
    code = "".join(
        (STATIC_DIR / "js" / name).read_text(encoding="utf-8")
        for name in ("components/train-panel.js", "components/runs-feed.js", "pages/models.js")
    )
    for route in ("/train", "/runs", "/models", "/api/families", "/api/devices", "/api/jobs/"):
        assert route in code, route
    assert "/labels" not in code.replace("/labels/summary", "")  # a training never writes a label
    assert "weights_consent_required" in code  # the first download asks first


@needs_node
def test_the_train_card_follows_the_next_training_after_one_is_cancelled():
    runs = (
        "[{job: 'j9', kind: 'memory', state: 'queued'}, {job: 'j8', kind: 'finetune', state: 'queued'},"
        " {job: 'j7', kind: 'finetune', state: 'queued'}, {job: 'j6', kind: 'finetune', state: 'done'}]"
    )
    expression = f"[nextTraining({runs}, 'j8'), nextTraining({runs}, 'j7'), nextTraining([], 'j1')]"
    after_eight, after_seven, none = node_json(("components", "train-panel.js"), "nextTraining", expression)
    assert after_eight == {"id": "j7"} and after_seven == {"id": "j8"} and none is None


def test_learn_again_in_train_is_primary_and_disabled_with_its_reason_when_no_family_can_be_used():
    train = read_static("js", "components", "train-panel.js")
    panel = read_static("js", "components", "learn-panel.js")
    assert 's.picker.family() === null ? t("ui.models.picker.none_usable") : ""' in train
    assert "primary: true" in train and "compact: true" in train
    assert train.index("s.memoryHost, s.boxAuto.element, el(") < train.index("s.start, s.learn.button")
    assert 'primary ? "btn-primary" : "btn-secondary"' in panel and 'choice !== ""' in panel
    assert "ui.retry" in panel and "ui.learn.failure.details" in panel
    assert "notice notice-danger" in panel


def test_the_toast_of_a_trained_version_says_where_the_suggestions_come_from():
    train = read_static("js", "components", "train-panel.js")
    assert "ui.models.train.done_pinned" in train and "ctx.info().current" in train
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{current}" in words["ui.models.train.done_pinned"]
        assert "{current}" not in words["ui.models.train.done"]
        assert "{model}" in words["ui.models.train.done_no_boxes"]


def test_the_toast_of_a_version_that_suggested_no_box_says_to_draw_them():
    train = read_static("js", "components", "train-panel.js")
    assert "ended.result?.levels" in train and 't("ui.models.train.done_no_boxes", { model })' in train


def test_a_device_the_family_cannot_use_keeps_its_reason_for_the_keyboard_and_the_screen_reader():
    panel = read_static("js", "components", "train-panel.js")
    assert (
        '"aria-disabled": item.reason ? "true" : null' in panel
        and '"aria-describedby": item.reason ? `train-device-${item.key}-why` : null' in panel
    )
    assert "disabled: item.reason" not in panel


def test_every_not_measured_dead_end_links_to_the_keep_to_measure_dialog():
    """The dead ends open the Data dialog, which sends the share or the images (#608)."""
    for parts in (
        ("components", "train-panel.js"),
        ("components", "version-card.js"),
        ("components", "evaluate-measure.js"),
        ("pages", "evaluate.js"),
    ):
        script = read_static("js", *parts)
        assert "reserve-link.js" in script, parts
    link = read_static("js", "components", "reserve-link.js")
    assert 'reserve: "1"' in link and "ui.models.boxrun.reserve" in link
    dialog = read_static("js", "components", "reserve-dialog.js")
    assert "labels/reserve" in dialog and "labels/promote" in dialog and "actionLabel" in dialog
    # issue #1148: the share says what it keeps, and warns when a class stays too small to measure, before
    assert "labels/reserve/preview?percent=" in dialog and "ui.reference.reserve.too_few" in dialog
    assert 'select.addEventListener("change", () => chooseShare(' in dialog
    library = read_data_page()
    assert 'takeFlag("reserve", "1")' in library and "startReserveShare" in library
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="selection-reserve"' in page
    for language in ("en", "pt"):
        for key in ("ui.reference.reserve.button", "ui.reference.reserve.confirm", "error.not_reservable"):
            assert key in texts(language)


def test_train_waits_for_examples_and_no_card_shows_what_was_measured_on_this_machine():
    """No weights question without examples, no time or size measured here, no lost compare job (#608)."""
    train = read_static("js", "components", "train-panel.js")
    assert "start.disabled = blocked || total === 0" in train and "start.title = total === 0" in train
    card = read_static("js", "components", "version-card.js")
    assert "formatBytes" not in card and "formatDuration" not in card
    assert "durationOf" not in read_static("js", "components", "run-list.js")
    compare = read_static("js", "components", "compare-panel.js")
    assert "measureStatus(ctx.info().models.find" in compare and "reserveLink()" in compare
    for language in ("en", "pt"):
        assert "m{a}" in texts(language)["error.models_not_comparable"]
        for key in ("ui.models.runs.col_duration", "ui.models.card.took", "ui.models.card.weights"):
            assert key not in texts(language)


def test_the_device_hint_follows_the_device_chosen():
    train = read_static("js", "components", "train-panel.js")
    assert "ui.models.train.device_help_cpu" in train and "ui.models.train.device_help_gpu" in train


def test_the_train_side_says_a_slow_cpu_and_the_estimate_of_the_project():
    panel = read_static("js", "components", "train-panel.js")
    assert "family?.devices?.[kind] ===" in panel and "pastRate(s.feed.runs()" in panel
    assert "ui.models.train.slow_device" in panel  # a GPU the family marks slow warns too
    assert "drawPace(s, boxes ? state.support : total)" in panel


def test_detection_training_says_that_only_complete_images_teach_and_label_says_what_complete_does():
    """Issue #1200: a person who drew a box is never told there are none; Complete is explained."""
    panel = read_static("js", "components", "train-panel.js")
    assert (
        "words.none_open && s.ctx.inProgress > 0" in panel and panel.count("noExamples(s, words)") == 3
    )  # the function and its two uses
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.models.train.no_boxes_complete", "ui.models.train.no_objects_complete"):
            assert texts[key] and texts[key] != texts[key.replace("_complete", "")]
        assert "{shown}" in texts["ui.models.train.in_progress.other"]
        assert (
            "Complete" in texts["ui.models.train.in_progress.other"]
            or "completa" in texts["ui.models.train.in_progress.other"]
        )
        assert texts["ui.boxes.footer.not_complete"] != texts["ui.boxes.footer.not_complete"].split(":")[0]


def test_the_train_screen_shows_progress_and_cancel_beside_the_button_and_says_what_a_cancel_kept():
    """Issue #1197: fine-tuning shows its state next to Train, and a cancelled run says nothing was lost."""
    panel = read_static("js", "components", "train-panel.js")
    assert (
        'el("div", { class: "side-actions" }, s.working, s.start' in panel
        and "paintWorking(s, found);" in panel
    )
    assert 'found.state === "cancelled" ? t("ui.models.runs.cancelled_note")' in panel
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{done}" in texts["ui.models.train.working"] and "{total}" in texts["ui.models.train.working"]


def test_the_status_line_by_train_follows_the_step_of_a_run_by_example():
    """Issue #1521: a run by example has no epoch, so its line names the step instead of "Preparing"."""
    panel = read_static("js", "components", "train-panel.js")
    assert 'typeof found.step === "string"' in panel and "stepStatus(found)" in panel
    assert "export function stepStatus" in read_static("js", "components", "run-detail.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{step}" in texts["ui.models.run.working_step"]
