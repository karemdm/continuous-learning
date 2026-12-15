from tests.continuous_learning.web.page_helpers import read_static


def test_the_export_dialog_leaves_images_and_weights_off_and_lists_the_licences_of_the_weights():
    dialogs = read_static("js", "components", "archive-dialogs.js")
    assert (
        "checked" not in dialogs.split("function checkField", 1)[1].split("}", 1)[0]
    )  # both boxes start off
    assert "body = { folder, images: s.images.input.checked, weights: s.weights.input.checked" in dialogs
    assert (
        "/archive/weights`" in dialogs and "licenceItem" in dialogs and "ui.archive.research_only" in dialogs
    )
    assert "list.hidden = !weights.input.checked" in dialogs  # the licences show once the box is ticked
    assert 'mode: "folder"' in dialogs and 'mode: "zip"' in dialogs  # the picker of the imports
    assert "s.warning.confirmed(folder)" in dialogs  # the same warning about a system folder
