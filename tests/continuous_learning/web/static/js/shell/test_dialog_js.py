from tests.continuous_learning.web.page_helpers import read_component, read_static


def test_every_dialog_is_removed_without_waiting_for_the_close_event():
    helper = read_static("js", "shell", "dialog.js")
    assert "export function closeAndClean(dialog, onClosed)" in helper
    assert helper.count('addEventListener("close"') == 1 and 'dialog.addEventListener("cancel"' in helper
    for path in (
        ("shell", "dialog.js"),
        ("components", "lightbox.js"),
        ("components", "curation", "curation-gallery.js"),
    ):
        assert "closeAndClean(" in read_static("js", *path)
    for path in (("components", "lightbox.js"), ("components", "curation", "curation-gallery.js")):
        assert 'addEventListener("close"' not in read_static("js", *path)


def test_dialogs_and_mark_complete_share_the_in_flight_guard():
    # the form check of a dialog turns its button on again, so the button alone cannot stop a double click
    dialog = read_static("js", "shell", "dialog.js")
    assert "await guarded(item, () => item.onClick?.())" in dialog
    assert "outcome !== false && outcome !== SKIPPED" in dialog
    marks = read_component("box-marks.js")
    assert "busy(COMPLETE_KEY)" in marks
    moving = marks[marks.index("if (s.autoAdvance) {") :]
    assert moving.index("hold(COMPLETE_KEY);") < moving.index("s.queue.move(1);")
