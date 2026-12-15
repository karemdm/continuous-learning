from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


def test_every_edit_mark_and_undo_goes_through_the_copy_and_leaving_drops_it():
    marks = read_static("js", "components", "boxes", "box-marks.js")
    assert marks.count("keepCopy(s);") == 2  # editing a box and a mark on the image both keep the copy
    assert "if (back && undoCopy(s)) {" in marks
    nav = read_static("js", "components", "boxes", "box-nav.js")
    assert "dropPendingCopies(s, image ? image.id : null);" in nav


@needs_node
def test_undo_while_a_polygon_is_drawn_removes_its_last_vertex():
    # the global undo took back the last saved polygon and dropped the vertices being placed
    expression = (
        "(() => { const done = [];"
        " const s = { shaped: true, queue: { current: () => { done.push('saved'); } },"
        " editor: { drawing: () => true, removeLastPoint: () => done.push('vertex') } };"
        " travel(s, true); travel(s, false); return done; })()"
    )
    found = node_json(("components", "boxes", "box-marks.js"), "travel", expression)
    assert found == ["vertex"]


@needs_node
def test_a_move_or_resize_says_where_the_box_is_now_and_other_changes_keep_their_short_sentence():
    expression = (
        "(() => { const s = { editor: { selected: () => ({ id: 'b1' }) },"
        " say: (key, p) => key + (p ? ' ' + [p.x, p.y, p.width, p.height].join(',') : '') };"
        " const boxes = [{ id: 'b1', bbox: [0.5, 0.25, 0.25, 0.5] }, { id: 'b2', bbox: [0, 0, 1, 1] }];"
        " const image = { width: 400, height: 200 };"
        " return ['move', 'resize', 'delete'].map((kind) => doneText(s, boxes, kind, image)); })()"
    )
    found = node_json(("components", "boxes", "box-marks.js"), "doneText", expression)
    assert found == [
        "ui.boxes.done.move_at 200,50,100,100",
        "ui.boxes.done.resize_at 200,50,100,100",
        "ui.boxes.done.delete",
    ]


def test_delete_all_asks_first_naming_the_count_and_offers_undo_after():
    marks = read_static("js", "components", "boxes", "box-marks.js")
    asked = marks[marks.index("export function removeAllBoxes") : marks.index("function deleteEveryBox")]
    assert "openDialog({" in asked and "s.editor.deleteAll()" not in asked
    assert 's.say("ui.boxes.delete_all.title", { count })' in asked and 'kind: "danger"' in asked
    deleted = marks[marks.index("function deleteEveryBox") :]
    assert "s.editor.deleteAll()" in deleted and 'actionLabel: t("ui.label.undo")' in deleted
