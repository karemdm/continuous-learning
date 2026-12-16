from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts


def test_the_tasks_panel_lists_tasks_with_jobs_and_deletes_with_the_confirmed_count():
    panel = read_static("js", "components", "task-list.js")
    assert "/tasks?type=" in panel and "/jobs?type=" in panel and "ui.tasks.incomplete" in panel
    assert "labelJob(task.id, job.n)" in panel and 'sectionHref("label", task, job)' in panel
    dialogs = read_static("js", "components", "task-dialogs.js")
    assert (
        "?confirm=${impact.images}" in dialogs
        and 'method: "DELETE"' in dialogs
        and "ui.tasks.delete.body" in dialogs
    )
    assert "/impact?job=${job}" in dialogs and "ui.jobs.delete.renumber" in dialogs
    assert "deleteJobDialog(" in panel and "ui.jobs.menu.delete" in panel
    assert '{ method: "PATCH", body: { name: input.value }' in dialogs


def test_every_progress_bar_of_overview_label_and_search_has_an_accessible_name():
    # the bars had only a value text, so a screen reader said "24 of 24" with no subject
    base = ("js", "components")
    assert '"aria-label": name === null' in read_static(*base, "task-list.js")
    assert '"aria-label": `${t("ui.goal.title")}: ${name}`' in read_static(*base, "goal-card.js")
    assert 'bar.setAttribute("aria-label", t("ui.label.progress.title"))' in read_static(
        *base, "label-progress.js"
    )
    assert '"aria-labelledby": ts.text.id' in read_static(*base, "text-search.js")
    assert texts("pt")["ui.progress.named"] == "Progresso do rótulo: {name}"
    assert '"aria-labelledby": "import-title"' in read_static(*base, "import-card.js")


def test_tasks_and_jobs_show_their_open_notes_as_a_chip():
    tasks = read_static("js", "components", "task-list.js")
    assert "export function notesChip(count)" in tasks and 't("ui.notes.open_count", { count })' in tasks
    assert "notesChip(task.notes ?? 0)" in tasks and "notesChip(job.notes ?? 0)" in tasks
    assert ".notes-chip {" in read_static("css", "data.css")


def test_a_job_row_has_a_menu_of_its_state_saved_with_patch():
    panel = read_static("js", "components", "task-list.js")
    assert 'const JOB_STATES = ["new", "in_progress", "done"];' in panel
    assert '/tasks/${task.id}/jobs/${job.n}`, { method: "PATCH", body: { state }' in panel
    assert 'el("td", {}, stateSelect(s, task, job))' in panel and 't("ui.jobs.state.named"' in panel
    assert texts("pt")["ui.jobs.state.in_progress"] == "Em andamento"
    assert texts("en")["ui.jobs.state.done"] == "Completed"
    assert ".tasks-table .job-row > :nth-child(5) { display: block; }" in read_static("css", "data.css")
