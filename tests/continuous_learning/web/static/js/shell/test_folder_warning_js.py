from tests.continuous_learning.web.page_helpers import needs_node, node_run

MODULE = ("shell", "folder-warning.js")


@needs_node
def test_a_path_is_not_confirmed_before_it_was_warned_about():
    seen = node_run(
        MODULE,
        """
const warning = mod.createFolderWarning();
return warning.confirmed("C:/Windows");
""",
    )
    assert seen is False


@needs_node
def test_a_system_folder_error_is_a_warning_and_confirms_that_path_only():
    seen = node_run(
        MODULE,
        """
const warning = mod.createFolderWarning();
const system = warning.note({ code: "folder_is_system" }, "C:/Windows");
return { system, same: warning.confirmed("C:/Windows"), other: warning.confirmed("C:/Data") };
""",
    )
    assert seen == {"system": True, "same": True, "other": False}


@needs_node
def test_a_drive_root_error_is_a_warning_too():
    seen = node_run(
        MODULE,
        """
const warning = mod.createFolderWarning();
return { root: warning.note({ code: "folder_is_drive_root" }, "D:/"), again: warning.confirmed("D:/") };
""",
    )
    assert seen == {"root": True, "again": True}


@needs_node
def test_another_error_is_not_a_warning_and_changing_the_path_asks_again():
    seen = node_run(
        MODULE,
        """
const warning = mod.createFolderWarning();
const other = warning.note({ code: "name_taken" }, "C:/x");
const afterOther = warning.confirmed("C:/x");
warning.note({ code: "folder_is_system" }, "C:/Windows");
warning.note({ code: "folder_is_system" }, "C:/Program Files");
const first = warning.confirmed("C:/Windows");
const second = warning.confirmed("C:/Program Files");
return { other, afterOther, first, second };
""",
    )
    assert seen == {"other": False, "afterOther": False, "first": False, "second": True}


@needs_node
def test_each_dialog_has_its_own_memory():
    seen = node_run(
        MODULE,
        """
const one = mod.createFolderWarning();
const two = mod.createFolderWarning();
one.note({ code: "folder_is_system" }, "C:/Windows");
return { one: one.confirmed("C:/Windows"), two: two.confirmed("C:/Windows") };
""",
    )
    assert seen == {"one": True, "two": False}
