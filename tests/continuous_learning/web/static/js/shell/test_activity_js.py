import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_names_are_shown_and_read_out_instead_of_internal_ids():
    js = STATIC_DIR / "js"
    activity = (js / "shell" / "activity.js").read_text(encoding="utf-8")
    assert (
        "names.get(job.project)" in activity and '"/api/projects"' in activity
    )  # the project name, not p0001
    runs = (js / "components" / "run-list.js").read_text(encoding="utf-8")
    assert "text: runName(run)" in runs and "ui.models.runs.name" in runs and "text: run.job" not in runs
    picker = (js / "components" / "model-picker.js").read_text(encoding="utf-8")
    assert (
        "id: `pick-family-${item.id}-name`" in picker
        and '"aria-labelledby": `pick-family-${item.id}-name`' in picker
    )
    assert "aria-disabled" not in picker  # only usable families
    dialogs = (js / "components" / "project-dialogs.js").read_text(encoding="utf-8")
    assert '"aria-labelledby": `np-type-${item.id}-title`' in dialogs
    compare = (js / "components" / "compare-panel.js").read_text(encoding="utf-8")
    assert 'el("caption", { class: "sr-only", text: t("ui.models.compare.classes") })' in compare


def test_a_job_that_started_again_after_a_restart_says_so_in_activity_and_in_the_run():
    """`resumed` of the job is a sentence in the Activity row and in the card of the run."""
    activity = read_static("js", "shell", "activity.js")
    assert (
        "job.resumed > 0 && ACTIVE.includes(job.state) ? "
        'el("span", { class: "activity-phase muted", text: t("ui.activity.restarted") })' in activity
    )
    detail = read_static("js", "components", "run-detail.js")
    assert (
        "t(key)" in detail
        and "ui.models.run.restarted_ended" in detail
        and detail.count("...restartedNote(run)") == 2
    )
    assert "...restartedNote(run)" in read_static("js", "components", "run-list.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.activity.restarted"] and texts["ui.models.run.restarted"]
        assert (
            "version" not in texts["ui.models.run.restarted_ended"]
            and "versão" not in texts["ui.models.run.restarted_ended"]
        )


def test_activity_names_the_learning_not_its_preparation_and_shows_the_step_as_a_detail():
    """The embed job that a learning queued is named after the learning; the step is a second line."""
    activity = read_static("js", "shell", "activity.js")
    assert 'job.kind === "ml_embed" && job.params?.learn_type ? "learn_and_suggest"' in activity
    assert '"activity-phase muted"' in activity
    assert ".activity-phase {" in read_static("css", "shell.css")


def test_activity_keeps_the_finished_jobs_with_filters_their_error_and_a_link_to_what_they_made():
    """Done, failed and cancelled jobs stay under the running ones; chips filter them; a training links to
    its run."""
    activity = read_static("js", "shell", "activity.js")
    assert 'done: ["done"], failed: ["failed", "cancelled"], versions: [] };' in activity
    assert 'modelsHref(job.project, "runs", { run: job.id })' in activity
    assert 'job.state === "failed" && job.error_code' in activity
    assert "codeText(job.error_code, job.error_params)" in activity
    assert "formatDate(job.finished)" in activity and "count.textContent = String(running);" in activity
    css = read_static("css", "shell.css")
    assert ".activity-filters {" in css and ".activity-error {" in css
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for name in ("all", "active", "done", "failed", "label"):
            assert texts[f"ui.activity.filter.{name}"]
        for state in ("done", "failed", "cancelled"):
            assert texts[f"ui.activity.state.{state}"]
