from tests.continuous_learning.web.page_helpers import read_static


def test_the_data_page_flags_images_from_the_selection_bar_the_viewer_and_filters_them_with_chips():
    # the badge with the note in its tooltip, the chips, the Flag button of the selection bar
    # and the viewer
    flags = read_static("js", "components", "data", "data-flags.js")
    assert 'insertBefore(button, q("#selection-remove"))' in flags and 'id: "selection-flag"' in flags
    assert '"ui.flags.filter_flagged"' in flags and '"ui.flags.filter_not_checked"' in flags
    assert "readMarks(s.project.id, s.project.type)" in flags and "applyFlagChange(loaded, change)" in flags
    assert "noteInput(" in flags and 'createFlagRow({ id: "flag-note-viewer"' in flags
    assert "sendFlag(s.project.id, change, failure" in flags
    shared = read_static("js", "components", "image-flags.js")
    assert "/flags/add" in shared and "/flags/remove" in shared and "FLAG_NOTE_MAX = 200" in shared
    assert "errorText(error)" in shared and "export async function sendFlag(" in shared
    assert "maxlength: String(FLAG_NOTE_MAX)" in read_static("js", "components", "flag-row.js")
    assert 'class: "thumb-flag", title' in shared
    assert "...markQuery(s.marks)" in read_static("js", "components", "data", "data-state.js")
    assert "buildFlags(s);" in read_static("js", "components", "data-library.js")
    assert "clearMarks(s, false);" in read_static("js", "components", "data", "data-review.js")
    paint = read_static("js", "components", "data", "data-paint.js")
    assert "|| marksChosen(s.marks);" in paint and '"ui.flags.nomatch"' in paint
    assert 'flag: "M5 21V4' in read_static("js", "shell", "icons.js")
    css = read_static("css", "flags.css")
    assert ".thumb-flag {" in css and ".selection-flag-text { display: none; }" in css


def test_data_filters_by_open_notes_with_a_chip_and_a_link():
    flags = read_static("js", "components", "data", "data-flags.js")
    assert '{ id: "notes", marks: { notes: true }, text: "ui.notes.filter", count: "open_notes" }' in flags
    assert "setMarks(s, { ...s.marks, notes: !s.marks.notes });" in flags
    marks = read_static("js", "components", "image-flags.js")
    assert '...(marks.notes ? { open_notes: "true" } : {})' in marks and "Boolean(marks.notes)" in marks
    assert 'notes: takeFlag("notes", "1")' in read_static("js", "components", "data", "data-state.js")


def test_the_flag_chips_and_the_flag_button_follow_a_change_of_language():
    flags = read_static("js", "components", "data", "data-flags.js")
    assert "export function paintFlagsLanguage(s) {" in flags
    assert 'button.querySelector(".selection-flag-text").textContent = label;' in flags
    assert "paintFlagsLanguage(s);" in read_static("js", "components", "data", "data-controls.js")
