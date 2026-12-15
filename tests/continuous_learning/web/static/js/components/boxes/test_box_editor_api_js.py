from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_tab_leaves_the_image_after_the_last_box_and_before_the_first_one():
    # issue #1511: Tab went round the boxes for ever, so the controls after the image could not be reached
    expression = (
        "[[1, 1], [1, -1], [2, 1], [2, -1], [null, 1], [null, -1]]"
        ".map(([at, step]) => EDITOR_API.atEdge({boxes: [{id: 1}, {id: 2}], selectedId: at}, step))"
    )
    module = ("components", "boxes", "box-editor-api.js")
    assert node_json(module, "EDITOR_API", expression) == [False, True, True, False, False, False]
    keys = read_static("js", "components", "boxes", "box-shortcuts.js")
    assert 'event.code === "Tab" && canWalk(s, event)' in keys
