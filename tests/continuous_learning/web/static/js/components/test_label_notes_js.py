from tests.continuous_learning.web.page_helpers import read_static


def test_label_notes_list_write_and_resolve_the_notes_of_the_image_and_of_the_job():
    notes = read_static("js", "components", "label-notes.js")
    assert '/notes${search ? `?${search}` : ""}' in notes
    assert "body: { resolved }" in notes and "shape: n.selected()" in notes
    assert 'state: "open"' in notes and "scopeQuery(scope)" in notes
    assert 'keyMatch("label.note"' in notes and 'onOpen: () => s.tabs.show("notes")' in notes
    assert "export const NOTE_MAX = 500;" in notes


def test_both_label_screens_have_the_note_button_the_tab_and_shift_t():
    for module, badge in (
        (("label", "label-init.js"), 's.notes = labelNotes(s, q(s, "#label-flag-badge"));'),
        (("boxes", "box-build.js"), 's.notes = labelNotes(s, s.q("#label-flag-badge"), {'),
    ):
        built = read_static("js", "components", *module)
        assert badge in built and "notes: s.notes });" in built and "notesTab(s)," in built
    assert "s.notes?.show(image);" in read_static("js", "components", "label-info.js")
    wire = read_static("js", "components", "label", "label-wire.js")
    assert wire.index("noteKey(s),") < wire.index("match: isLetter")  # Shift + T before the class search
    assert "noteKey(s)," in read_static("js", "components", "boxes", "box-shortcuts.js")
    catalog = read_static("js", "shell", "key-catalog.js")
    assert 'fixed("label.note", "Shift + T", "ui.notes.key", { codes: ["KeyT"], shift: true })' in catalog
    assert ".label-note-button {" in read_static("css", "flags.css")
