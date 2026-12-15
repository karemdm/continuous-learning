from tests.continuous_learning.web.page_helpers import read_static


def test_a_delete_is_refused_up_front_with_the_reason_in_words_while_a_job_uses_the_project():
    impact = read_static("js", "components", "delete-impact.js")
    assert "export function busyText(impact)" in impact and "reasonText(impact.busy)" in impact
    tasks = read_static("js", "components", "task-dialogs.js")
    assert "text: busyText(impact)" in tasks and 'querySelector(".btn-danger").disabled = true' in tasks
    project = read_static("js", "components", "project-dialogs.js")
    assert "Boolean(impact.busy) || !matches()" in project
