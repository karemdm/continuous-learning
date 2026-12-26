import json
import re

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_empty_states_and_folder_dialog_point_to_the_labeled_import_and_the_reference():
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'data-i18n="ui.data.empty.labeled"' in page
    hint = read_static("js", "components", "folder-hint.js")
    assert "/api/browse?" in hint and "MIN_SUBFOLDERS = 2" in hint and "ui.data.folder.labeled_hint" in hint
    dialog = read_static("js", "components", "folder-dialog.js")
    assert "createFolderHint(" in dialog and "openLabeled" in dialog
    assert 'startImport(s, "labeled")' in read_static("js", "components", "data", "data-import.js")
    assert "ui.evaluate.empty.ways" in read_static("js", "pages", "evaluate.js")
    for key in (
        "ui.data.empty.labeled",
        "ui.data.folder.labeled_hint",
        "ui.data.folder.labeled_go",
        "ui.evaluate.empty.ways",
    ):
        assert key in texts("en") and key in texts("pt"), key


def test_settings_lists_the_templates_with_a_confirmed_delete_that_keeps_the_projects_made_from_them():
    html = read_static("..", "templates", "index.html")
    assert 'id="templates-card"' in html and "data-templates-body" in html
    assert 'showTemplates(page.querySelector("#templates-card"), stop.signal)' in read_static("js", "main.js")
    listing = read_static("js", "components", "template-list.js")
    assert 'api("/api/templates"' in listing and 'method: "DELETE"' in listing
    assert "confirmDelete(template, reload)" in listing and 'kind: "danger"' in listing


def test_overview_shows_the_goal_card_with_a_goal_that_never_blocks_anything():
    html = read_static("..", "templates", "index.html")
    assert 'id="project-progress"' in html
    card = read_static("js", "components", "goal-card.js")
    assert "/goal" in card and 'method: "PUT"' in card
    assert 'sectionHref("label", null, null, { class: classId })' in card
    assert "drawGoalCard(progress" in read_static("js", "components", "project-summary.js")
    css = read_static("css", "projects.css")
    assert ".goal-note .btn-link { min-block-size: var(--hit-min); }" in css
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for key in re.findall(r't\("(ui\.goal\.[a-z_]+)"', card):
            assert key in words, (language, key)


def test_label_header_and_train_show_the_goal_as_a_quiet_line_and_the_pace_is_an_estimate():
    html = read_static("..", "templates", "index.html")
    assert 'id="label-goal"' in html
    status = read_static("js", "components", "goal-status.js")
    assert "pace.recent > 0" in status  # no pace sentence when nothing was labeled in the window
    assert "/pace" in status and "class: `muted ${className}`" in status and "pace?.enough" in status
    assert "createGoalLine(s.project, { withPace: true" in read_static(
        "js", "components", "label", "label-init.js"
    )
    assert "createGoalLine(s.project, { withPace: true" in read_static(
        "js", "components", "boxes", "box-build.js"
    )
    train = read_static("js", "components", "train-panel.js")
    assert 'createGoalLine(project, { className: "train-goal" })' in train and "s.goal.element" in train
    assert "disabled" not in status  # the note never blocks a button
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for key in ("ui.goal.pace", "ui.goal.met", "ui.goal.under.one", "ui.goal.under.other"):
            assert key in words, (language, key)
        for key in ("ui.goal.pace", "ui.goal.days_left.one", "ui.goal.days_left.other"):
            assert "estim" in words[key], (language, key)
        # the pace divides by calendar days, the days without labeling included
        assert {"en": "calendar", "pt": "corrido"}[language] in words["ui.goal.pace"]


def test_the_first_screen_names_the_four_types_and_that_images_stay_local():
    """The line above the three steps says what the app does for every type; the steps name none."""
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'data-i18n="ui.projects.empty"' in page
    verbs = {
        "en": ("classify", "find", "outline", "spot"),
        "pt": ("classificar", "encontrar", "contornar", "achar"),
    }
    for lang in ("en", "pt"):
        words = texts(lang)
        line = words["ui.projects.empty"]
        for verb in verbs[lang]:
            assert verb in line.lower()
        assert "comput" not in line.lower()  # no machine named on screen
        for key in ("ui.onboarding.step_two.body", "ui.onboarding.step_three.body"):
            assert "sort" not in words[key] and "organizar" not in words[key]
        # how many to label is the goal per class, never a fixed number of its own
        step = words["ui.onboarding.step_three.body"]
        assert words["ui.goal.field"].lower() in step and not any(char.isdigit() for char in step)


def test_the_storage_intro_does_not_promise_that_nothing_is_deleted_while_the_trash_can_delete_projects():
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        intro = words["ui.storage.intro"]
        assert "never" not in intro and "nunca" not in intro
        assert words["ui.storage.trash.title"] in intro


def test_the_selection_bar_of_data_comes_after_the_grid_and_sticks_to_the_bottom():
    """A bar above the grid pushed the tiles down on the first tick, so a quick second click hit the bar."""
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert page.index('id="data-grid"') < page.index('id="selection-bar"')
    css = read_static("css", "data.css")
    bar = css[css.index(".selection-bar {") :][:200]
    assert "inset-block-end:" in bar and "inset-block-start" not in bar
