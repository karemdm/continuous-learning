from tests.continuous_learning.web.page_helpers import read_static


def test_copy_some_lists_the_objects_with_one_class_filter_and_never_copies_nothing():
    pick = read_static("js", "components", "boxes", "box-copy-pick.js")
    assert 'id: "label-copy-pick"' in pick and "copyPrevious(s, ids);" in pick
    assert "row.item.class_id === select.value" in pick  # one class ticks that class alone
    assert (
        "return false;" in pick and "if (ids.size === 0) {" in pick
    )  # the dialog stays open until something is ticked
    assert "view.reason === null" in pick  # offered only while the copy itself works
    assert "paintCopyPick(s);" in read_static("js", "components", "boxes", "box-strip.js")
    assert ".label-toolbar > #label-copy-pick" in read_static("css", "label.css")
    assert ".copy-pick-list .check { min-block-size: var(--hit-min); }" in read_static("css", "label.css")
