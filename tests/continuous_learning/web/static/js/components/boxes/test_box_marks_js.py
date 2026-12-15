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
