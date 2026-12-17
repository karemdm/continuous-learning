import json
import re

from tests.continuous_learning.web.page_helpers import read_static, scripts

from continuous_learning.web.pages import STATIC_DIR


def test_a_version_becomes_current_only_after_the_person_confirmed_and_nothing_else_does_it():
    js = STATIC_DIR / "js"
    writers = [
        path.relative_to(js).as_posix()
        for path, text in scripts()
        if re.search(r"/models/\$\{[^}]+\}/current[`\"']\s*,\s*\{\s*method: \"POST\"", text)
    ]
    assert writers == ["components/version-actions.js"]  # the one place that makes a version current
    lists = (js / "components" / "version-list.js").read_text(encoding="utf-8")
    assert "confirmMakeCurrent(" in lists and lists.index("confirmMakeCurrent(") < lists.index(
        "makeCurrent(s.ctx"
    )
    for name in (
        "compare-panel.js",
        "compare-verdict.js",
        "learning-curve.js",
        "evaluate-measure.js",
        "train-panel.js",
    ):
        assert "makeCurrent" not in (js / "components" / name).read_text(encoding="utf-8"), name
    assert "makeCurrent" not in (js / "pages" / "evaluate.js").read_text(encoding="utf-8")


def test_a_model_export_without_the_onnx_package_shows_the_server_message_under_the_field():
    code = (STATIC_DIR / "js" / "components" / "version-actions.js").read_text(encoding="utf-8")
    assert "/export" in code and "errorText(failure)" in code and "quiet: true" in code
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        text = texts["error.export_not_installed"]
        assert "README" in text and "pip" not in text  # the guide, never a command to run
        assert "{python}" not in text and "{missing}" in text


def test_a_model_export_says_where_the_files_went_and_shows_that_it_is_working():
    """The dialog shows a status while the job runs, and the message names the folder."""
    code = (STATIC_DIR / "js" / "components" / "version-actions.js").read_text(encoding="utf-8")
    assert (
        'role: "status"' in code
        and "ui.models.export.checking" in code
        and "ui.models.export.working" in code
    )
    assert "ended.result?.folder" in code and "ui.models.export.checked" in code
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert "{folder}" in texts["ui.models.export.done"] and "model.onnx" in texts["ui.models.export.done"]
        assert "{model}" in texts["ui.models.export.working"]


def test_a_version_is_deleted_from_its_card_and_its_row_menu_after_reading_what_goes():
    actions = read_static("js", "components", "version-actions.js")
    assert "/models/${number}/impact" in actions and 'method: "DELETE"' in actions
    assert "impact.current" in actions and "busyText(impact)" in actions  # refused up front, in words
    assert '.btn-danger").disabled = true' in actions
    assert "actions.remove(card.number)" in read_static("js", "components", "version-card.js")
    listing = read_static("js", "components", "version-list.js")
    assert "createMenu" in listing and "remove: (number) => deleteVersionDialog(ctx, number)" in listing


def test_a_model_export_whose_file_was_not_checked_says_so_as_a_warning():
    code = read_static("js", "components", "version-actions.js")
    assert '"ui.models.export.not_checked"' in code and 'check === "skipped" ? "warn" : "ok"' in code
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert "ONNX Runtime" in texts["ui.models.export.not_checked"]
        assert "{model}" in texts["error.export_check_failed"]
