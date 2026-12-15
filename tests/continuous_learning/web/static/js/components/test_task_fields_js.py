import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_data_page, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_importing_asks_for_the_task_name_and_the_images_per_job_and_remembers_them():
    fields = read_static("js", "components", "task-fields.js")
    assert 'KEY_PREFIX = "job_size_"' in fields and "writeSetting(KEY_PREFIX + projectId" in fields
    for name in ("folder-dialog.js", "labeled-preview.js", "task-dialogs.js"):
        assert "createTaskFields" in read_static("js", "components", name), name
    assert "addFilesDialog(" in read_data_page()


def test_the_folder_import_says_how_to_copy_a_path_and_what_a_task_and_a_job_are():
    # issue #1146: a newcomer did not know how to get the full path, nor what "task" and "job" mean
    fields = read_static("js", "components", "task-fields.js")
    assert 't("ui.tasks.what")' in fields
    assert 't("ui.tasks.what")' in read_static("js", "components", "project-summary.js")  # the Overview tasks
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "Windows" in words["ui.data.folder.help"] and "Mac" in words["ui.data.folder.help"]
        assert "task" in words["ui.tasks.what"].lower() and "job" in words["ui.tasks.what"]
        assert "ImageFolder" not in words["ui.labeled.intro"]


@needs_node
def test_the_default_task_name_is_one_more_than_the_highest_task_number():
    names = "suggestTaskName, parseJobSize, jobCount"
    expression = (
        '[suggestTaskName([]), suggestTaskName([{name: "Task 1"}, {name: "task 7"}, {name: "Field trip"}]),'
        ' parseJobSize(""), parseJobSize(" 20 "), parseJobSize("0"), parseJobSize("2.5"),'
        ' parseJobSize("100001"), jobCount(57, 20), jobCount(57, null), jobCount(0, 5)]'
    )
    invalid = {"size": None, "valid": False}
    assert node_json(("components", "task-fields.js"), names, expression) == [
        "Task 1",
        "Task 8",
        {"size": None, "valid": True},
        {"size": 20, "valid": True},
        invalid,
        invalid,
        invalid,
        3,
        1,
        0,
    ]
