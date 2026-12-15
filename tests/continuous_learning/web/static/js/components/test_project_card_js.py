from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_the_projects_list_counts_progress_without_the_images_kept_to_measure():
    # issue #1150: the list said 80% (240 of 300) while Overview and Data said 100% (240 of 240)
    card = read_static("js", "components", "project-card.js")
    assert "labelableImages(project.images ?? 0, project.references ?? 0)" in card
    assert "labeledCount(project) / project.images" not in card
    projects = read_static("js", "pages", "projects.js")
    assert "/labels/summary" in projects and ".reference?.total" in projects


@needs_node
def test_change_type_is_in_the_project_menu_and_the_overview_and_says_what_happens_to_the_classes():
    # issue #1367: a type chosen by mistake could only be fixed by deleting the project
    card = read_static("js", "components", "project-card.js")
    assert 'icon: "sliders", onSelect: () => actions.changeType(project)' in card
    page = read_static("js", "pages", "projects.js")
    assert "changeTypeDialog(project, project.type, () => refresh(project.id))" in page
    summary = read_static("js", "components", "project-summary.js")
    assert "onChange: (type) => changeTypeDialog(project, type, onTypeAdded)," in summary
    assert 'onclick: () => onChange(item.id) }, icon("sliders"), t("ui.project.menu.change_type"))' in summary
    dialog = read_static("js", "components", "change-type-dialog.js")
    # a type that holds work says why it cannot change, and nothing can be sent
    assert 'codeText("type_not_empty", { type: t(`ui.type.${type}.chip`) })' in dialog
    assert 's.submit.disabled = blocked || chosen(s) === "";' in dialog
    notes = node_json(
        ("components", "change-type-dialog.js"),
        "classNotes",
        '[classNotes("classification", "anomaly"), classNotes("anomaly", "detection")]',
    )
    assert notes == [
        ["ui.project.change_type.classes", "ui.project.change_type.to_anomaly"],
        ["ui.project.change_type.classes", "ui.project.change_type.from_anomaly"],
    ]
    for lang in ("en", "pt"):
        assert "{type}" in texts(lang)["error.type_not_empty"]


def test_a_whole_project_is_exported_from_its_menu_and_imported_from_the_header_of_the_list():
    card = read_static("js", "components", "project-card.js")
    assert 'icon: "download", onSelect: () => actions.exportArchive(project)' in card
    page = read_static("js", "pages", "projects.js")
    assert (
        "mountArchive(root, refresh)" in page
        and "exportArchive: (project) => archive.exportProject(project)" in page
    )
    html = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="import-archive"' in html and 'id="archive-slot"' in html
    panel = read_static("js", "components", "archive-panel.js")
    assert "openArchiveImportDialog((job) => follow(s, job))" in panel
    assert "await s.refresh(ended.result.project)" in panel  # the new project is highlighted in the list
    assert "readSetting(DISMISSED_KEY" in panel  # a hidden report does not come back
