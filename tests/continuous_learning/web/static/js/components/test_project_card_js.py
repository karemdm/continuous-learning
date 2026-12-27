# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json, read_static

from continuous_learning.core.errors import texts

MODULE = ("components", "project-card.js")
CHANGE_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "change-type-dialog.js").as_uri())

CARD = """
const setAttribute = Element.prototype.setAttribute;
Element.prototype.setAttribute = function (name, value) {
  setAttribute.call(this, name, value);
  if (name === "value") this.value = String(value);  // a field built with a value shows it, as in a browser
};
window.addEventListener = () => {};
window.removeEventListener = () => {};
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const picked = [];
const actions = Object.fromEntries(["open", "edit", "changeType", "saveTemplate", "exportArchive", "remove"]
  .map((name) => [name, (project) => picked.push([name, project.id])]));
const project = { id: "p1", name: "Cats", classes: [], images: 300, references: 60, updated: "2026-12-01T10:00:00+00:00",
  type: "classification", typeList: [{ id: "classification", labeled: 240 }] };
const pick = (node, label) => node.querySelectorAll('[role="menuitem"]').find((item) => item.textContent === label).click();
"""


@needs_node
def test_the_projects_list_counts_progress_without_the_images_kept_to_measure():
    # the list said 80% (240 of 300) while Overview and Data said 100% (240 of 240)
    shown = dom_run(
        MODULE,
        CARD
        + """
        const cell = mod.projectRow(project, actions).querySelector(".cell-labeled");
        return [cell.textContent, cell.getAttribute("title")];
        """,
    )
    # "240 of 240 (100%)" under the column Labeled; the tooltip says it in the words of Data and Overview:
    # "240 of 240 labeled (100%) · 60 kept to measure"
    assert shown == ["ui.projects.labeled_cell", "ui.label.progress.text · ui.data.count.references"]
    assert '"/api/project-cards"' in read_static(
        "js", "pages", "projects.js"
    )  # the route counts the references of the first type


@needs_node
def test_the_tile_says_the_same_sentence_as_the_list_for_images_kept_to_measure():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const tile = mod.projectCard(project, actions).textContent;
        const plain = mod.projectCard({ ...project, references: 0 }, actions).textContent;
        const row = mod.projectRow({ ...project, references: 0 }, actions).querySelector(".cell-labeled").textContent;
        return { split: tile.includes("ui.projects.tile_meta_split"), plain: plain.includes("ui.projects.tile_meta_split"), row };
        """,
    )
    assert shown == {"split": True, "plain": True, "row": "ui.projects.labeled_cell"}


@needs_node
def test_change_type_is_in_the_project_menu_and_says_why_a_type_with_work_cannot_change():
    # a type chosen by mistake could only be fixed by deleting the project
    shown = dom_run(
        MODULE,
        CARD
        + """
        pick(mod.projectRow(project, actions), "ui.project.menu.change_type");
        let own = [{ id: "classification", changeable: false }];
        globalThis.fetch = async (url) => ({ ok: true, status: 200, headers: new Headers(),
          json: async () => ({ types: String(url).startsWith("/api/projects/") ? own : [{ id: "classification", available: true }, { id: "anomaly", available: true }] }) });
        const { changeTypeDialog } = await import("""
        + CHANGE_URL
        + """);
        const open = async () => {
          await changeTypeDialog(project, "classification", () => {});
          return document.querySelector("dialog");
        };
        const blocked = await open();
        const submit = (dialog) => dialog.querySelector(".dialog-foot .btn-primary");
        const out = { picked, blocked: [blocked.querySelector("#ct-reason").textContent, submit(blocked).disabled, blocked.querySelector('input[name="ct-type"]').disabled] };
        blocked.close();
        blocked.remove();
        own = [{ id: "classification", changeable: true }];
        const free = await open();
        const before = submit(free).disabled;
        const radio = free.querySelector('input[name="ct-type"]');
        radio.checked = true;
        radio.dispatchEvent(new Event("change", { bubbles: true }));
        out.free = [before, submit(free).disabled, free.querySelector("#ct-reason").textContent, free.querySelectorAll(".ct-notes p").length];
        return out;
        """,
    )
    assert shown["picked"] == [["changeType", "p1"]]
    assert shown["blocked"][1:] == [True, True] and shown["blocked"][0] != ""
    assert shown["free"] == [True, False, "", 2]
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


def test_the_projects_page_and_the_overview_open_change_type():
    page = read_static("js", "pages", "projects.js")
    assert "changeTypeDialog(project, project.type, () => refresh(project.id))" in page
    summary = read_static("js", "components", "project-summary.js")
    assert "onChange: (type) => changeTypeDialog(project, type, onTypeAdded)," in summary


@needs_node
def test_a_whole_project_is_exported_from_its_menu():
    shown = dom_run(
        MODULE,
        CARD + 'pick(mod.projectCard(project, actions), "ui.project.menu.export_archive");\nreturn picked;',
    )
    assert shown == [["exportArchive", "p1"]]


def test_a_whole_project_is_imported_from_the_header_of_the_list():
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


@needs_node
def test_a_project_shows_its_id_and_a_tag_with_the_colour_and_icon_of_each_type():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const two = { ...project, typeList: [{ id: "detection", labeled: 1 }, { id: "anomaly", labeled: 0 }] };
        const read = (node) => ({
          id: node.querySelector(".project-id").textContent,
          tags: node.querySelectorAll(".type-tag").map((tag) => [tag.dataset.type, Boolean(tag.querySelector("svg")), tag.textContent.length > 0]),
        });
        return { row: read(mod.projectRow(two, actions)), tile: read(mod.projectCard(two, actions)) };
        """,
    )
    expected = {"id": "p1", "tags": [["detection", True, True], ["anomaly", True, True]]}
    assert shown["row"] == expected and shown["tile"] == expected


@needs_node
def test_a_project_without_images_says_so_instead_of_zero_of_zero():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const empty = { ...project, images: 0, references: 0, typeList: [{ id: "classification", labeled: 0 }] };
        return [mod.projectRow(empty, actions).querySelector(".cell-labeled").textContent,
          mod.projectCard(empty, actions).querySelector(".project-dates").textContent.startsWith("ui.projects.no_images_yet")];
        """,
    )
    assert shown == ["ui.projects.no_images_yet", True]


@needs_node
def test_the_menu_has_one_edit_entry_and_offers_change_type_only_while_a_type_can_change():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const labels = (item) => mod.projectRow(item, actions).querySelectorAll('[role="menuitem"]').map((entry) => entry.textContent);
        const every = ["classification", "detection", "segmentation", "anomaly"].map((id) => ({ id, labeled: 0 }));
        const worked = [{ id: "classification", labeled: 3, changeable: false }];
        return { some: labels(project), all: labels({ ...project, typeList: every }), worked: labels({ ...project, typeList: worked }) };
        """,
    )
    assert "ui.project.edit" in shown["some"] and "ui.project.menu.change_type" in shown["some"]
    assert "ui.project.edit" in shown["all"] and "ui.project.menu.change_type" not in shown["all"]
    assert (
        "ui.project.menu.change_type" not in shown["worked"]
    )  # its only type holds labels: nothing can change
    assert shown["some"].count("ui.project.edit") == 1 and not any("rename" in item for item in shown["some"])


@needs_node
def test_the_classes_column_counts_the_classes_of_every_type_of_a_project():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const many = { ...project, classes: [], typeList: [
          { id: "classification", labeled: 0, classes: [] },
          { id: "anomaly", labeled: 0, classes: [{ id: "c1", name: "Normal", color: "#22aa22" }, { id: "c2", name: "Defect", color: "#cc2222" }] },
        ] };
        return mod.projectRow(many, actions).querySelector(".cell-classes").textContent;
        """,
    )
    assert shown.endswith("2") and "–" not in shown


@needs_node
def test_a_class_name_two_types_share_is_listed_once_in_the_row_and_the_tile():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const shared = [{ name: "blowhole", color: "#1f5fbf" }, { name: "break", color: "#f2a900" }];
        const two = { ...project, classes: [], typeList: [
          { id: "detection", labeled: 0, classes: shared.map((item, i) => ({ ...item, id: `c${i + 1}` })) },
          { id: "segmentation", labeled: 0, classes: [...shared.map((item, i) => ({ ...item, id: `c${i + 3}` })), { id: "c5", name: "rock", color: "#22aa22" }] },
        ] };
        const names = (node) => [...node.querySelectorAll(".class-swatches li")].map((li) => li.title);
        const row = mod.projectRow(two, actions);
        const tile = mod.projectCard(two, actions);
        return { row: names(row), tile: names(tile), total: row.querySelector(".class-total").textContent };
        """,
    )
    assert shown["row"] == shown["tile"] == ["blowhole", "break", "rock"]
    assert shown["total"] == "3"


@needs_node
def test_a_multi_label_project_says_so_in_its_type_tag_and_a_single_label_one_does_not():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const tag = (data) => mod.projectRow(data, actions).querySelector(".type-tag").textContent;
        return [tag(project), tag({ ...project, multi_label: true })];
        """,
    )
    assert shown == ["ui.type.classification.chip", "ui.type.classification.chip (ui.projects.multi_label)"]
