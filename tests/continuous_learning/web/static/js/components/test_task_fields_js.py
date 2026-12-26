# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_data_page, read_static

from continuous_learning.web.pages import STATIC_DIR

DIALOGS_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "task-dialogs.js").as_uri())


@needs_node
def test_importing_asks_for_the_task_name_and_the_images_per_job_and_remembers_them():
    shown = dom_run(
        ("components", "task-fields.js"),
        """
        const tasks = [{ name: "Task 2" }];
        const first = mod.createTaskFields({ projectId: "p1", tasks, images: 57 });
        first.element.querySelector(".task-job-size").value = "20";
        first.element.querySelector(".task-job-size").dispatchEvent(new Event("input"));
        const plan = first.element.querySelector(".task-plan").textContent;
        first.remember();
        const again = mod.createTaskFields({ projectId: "p1", tasks });
        const other = mod.createTaskFields({ projectId: "p2", tasks });
        const { addFilesDialog } = await import("""
        + DIALOGS_URL
        + """);
        addFilesDialog({ projectId: "p1", tasks, count: 57, onStart() {} });
        const dialog = document.querySelector("dialog");
        return { plan, name: first.input.getAttribute("value"), size: first.values().job_size, kept: localStorage.getItem("cl.job_size_p1"), again: again.element.querySelector(".task-job-size").getAttribute("value"),
          other: other.element.querySelector(".task-job-size").getAttribute("value"), dialog: ["#add-task-name", "#add-task-job-size"].map((id) => dialog.querySelector(id).getAttribute("value")) };
        """,
    )
    assert [shown["plan"], shown["name"], shown["size"]] == ["ui.tasks.plan.jobs", "Task 3", 20]
    assert shown["kept"] == "20" and shown["again"] == "20" and shown["other"] == ""  # remembered per project
    assert shown["dialog"] == ["Task 3", "20"]  # adding files asks with the same fields


def test_the_other_imports_ask_with_the_same_fields():
    # the folder and labeled imports and the Data page: whole dialogs and screens that do not run in Node
    for name in ("folder-dialog.js", "labeled-preview.js"):
        assert "createTaskFields" in read_static("js", "components", name), name
    assert "addFilesDialog(" in read_data_page()


@needs_node
def test_the_folder_import_says_what_a_task_and_a_job_are():
    # a newcomer did not know what "task" and "job" mean
    shown = dom_run(
        ("components", "task-fields.js"),
        'return mod.createTaskFields({ projectId: "p1", tasks: [] }).element.firstChild.textContent;',
    )
    assert shown == "ui.tasks.what"


def test_the_overview_says_what_a_task_is_and_the_help_says_how_to_copy_a_path():
    # the Overview tasks and the text files: no runtime equivalent in Node
    assert 't("ui.tasks.what")' in read_static("js", "components", "project-summary.js")
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "Windows" in words["ui.data.folder.copy.windows"] and "Mac" in words["ui.data.folder.copy.mac"]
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
