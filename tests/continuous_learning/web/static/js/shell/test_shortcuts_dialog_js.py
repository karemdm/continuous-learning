from tests.continuous_learning.web.page_helpers import read_static


def test_the_shortcuts_dialog_is_written_again_when_the_language_changes():
    dialog = read_static("js", "shell", "shortcuts-dialog.js")
    assert 'addEventListener("cl:language"' in dialog and "buildBody()" in dialog
