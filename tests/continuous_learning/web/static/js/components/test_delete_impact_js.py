# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

IMPACT = """
let busy = "import";
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ images: 3, labels: 0, references: 0, suggestions: 0, busy }), headers: new Headers() });
const dialog = () => document.querySelectorAll("dialog").at(-1);
"""


@needs_node
def test_a_busy_project_has_its_reason_in_words_and_an_idle_one_none():
    shown = dom_run(
        ("components", "delete-impact.js"),
        "return [mod.busyText({ busy: 'import' }), mod.busyText({ busy: null })];",
    )
    assert shown == ["ui.delete.busy", ""]


@needs_node
def test_a_task_delete_is_refused_up_front_with_the_reason_while_a_job_uses_the_project():
    shown = dom_run(
        ("components", "task-dialogs.js"),
        IMPACT
        + """
        await mod.deleteTaskDialog({ projectId: "p1", task: { id: "t1", name: "Task" }, onDeleted() {} });
        const refused = [dialog().querySelector(".form > .field-error").textContent, dialog().querySelector(".btn-danger").disabled];
        busy = null;
        await mod.deleteTaskDialog({ projectId: "p1", task: { id: "t1", name: "Task" }, onDeleted() {} });
        return [refused, [dialog().querySelector(".form > .field-error").textContent, dialog().querySelector(".btn-danger").disabled]];
        """,
    )
    assert shown == [["ui.delete.busy", True], ["", False]]


@needs_node
def test_a_project_delete_stays_off_while_a_job_uses_it_even_with_the_name_typed():
    shown = dom_run(
        ("components", "project-delete.js"),
        IMPACT
        + """
        const typeName = (value) => {
          const field = document.querySelector("#delete-project-name");
          const purge = document.querySelector("#delete-project-purge");
          purge.checked = true;
          purge.dispatchEvent(new Event("change"));
          field.value = value;
          field.dispatchEvent(new Event("input"));
          return dialog().querySelector(".btn-danger").disabled;
        };
        await mod.deleteProjectDialog({ id: "p1", name: "Cats" }, () => {});
        const refused = typeName("Cats");
        busy = null;
        await mod.deleteProjectDialog({ id: "p1", name: "Cats" }, () => {});
        return [refused, typeName("Dogs"), typeName("Cats")];
        """,
    )
    assert shown == [True, True, False]


@needs_node
def test_the_images_line_says_when_other_projects_keep_the_files():
    shown = dom_run(
        ("components", "delete-impact.js"),
        """
        const line = (kept) => mod.impactList({ images: 7, labels: 0, references: 0, suggestions: 0, kept }).querySelector("li").textContent;
        return [line(0), line(3), line(7)];
        """,
    )
    assert shown == [
        "ui.delete.impact.images",
        "ui.delete.impact.images_some_kept",
        "ui.delete.impact.images_all_kept",
    ]


@needs_node
def test_the_images_in_the_project_trash_get_their_own_line_only_when_there_are_some():
    shown = dom_run(
        ("components", "delete-impact.js"),
        """
        const lines = (trashed) => [...mod.impactList({ images: 7, labels: 0, references: 0, suggestions: 0, kept: 0, trashed }).querySelectorAll("li")].map((item) => item.dataset.impact);
        return [lines(0), lines(3)];
        """,
    )
    assert shown == [["images"], ["images", "trashed"]]


@needs_node
def test_nothing_to_count_hides_the_list_instead_of_saying_zero_images():
    shown = dom_run(
        ("components", "delete-impact.js"),
        """
        const list = (images) => mod.impactList({ images, labels: 0, references: 0, suggestions: 0, kept: 0 });
        return [[list(0).hidden, list(0).children.length], [list(2).hidden, list(2).children.length]];
        """,
    )
    assert shown == [[True, 0], [False, 1]]
