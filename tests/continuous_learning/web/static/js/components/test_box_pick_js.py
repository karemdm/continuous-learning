from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_box_screen, read_component


@needs_node
def test_a_box_inside_another_can_be_selected_and_a_repeated_click_walks_the_boxes_under_the_pointer():
    # issue #627: the outer suggestion took every click, so the box inside it could not be selected
    items = (
        '[{id: "outer", bbox: [0, 0, 0.8, 0.9]}, {id: "inner", bbox: [0.1, 0.4, 0.3, 0.4]},'
        ' {id: "far", bbox: [0.85, 0, 0.1, 0.1]}]'
    )
    under = f"boxesUnder({items}, {{x: 0.2, y: 0.5}})"
    expression = (
        f'[{under}, pressTarget({under}, null), pressTarget({under}, "outer"), clickTarget({under}, "outer"),'
        f' clickTarget({under}, "inner"), clickTarget({under}, "far"),'
        f" boxesUnder({items}, {{x: 0.5, y: 0.95}}), pressTarget([], null), clickTarget([], null),"
        f" drawOrder({items}).map((item) => item.id)]"
    )
    shown = node_json(
        ("components", "box-pick.js"), "boxesUnder, pressTarget, clickTarget, drawOrder", expression
    )
    assert shown == [
        ["inner", "outer"],  # the smallest first
        "inner",  # nothing selected: the smallest box under the pointer
        "outer",  # the selected box keeps the press, so it can be dragged from inside the other one
        "inner",  # a click on it goes on to the next box under the pointer
        "outer",  # and round again
        "inner",  # a box that is not under the pointer gives way to the smallest one
        [],
        None,
        None,
        ["outer", "inner", "far"],  # drawn largest first: a box inside another lies on top
    ]


@needs_node
def test_with_the_box_tool_a_click_on_a_suggestion_or_a_box_selects_it_and_a_drag_draws():
    """Issue #646: with the Box tool a click on a suggestion began a two-click box instead of selecting it."""
    expression = (
        "[boxToolClick({corner: false, suggestion: true, box: false}),"
        " boxToolClick({corner: false, suggestion: true, box: true}),"
        " boxToolClick({corner: false, suggestion: false, box: true}),"
        " boxToolClick({corner: false, suggestion: false, box: false}),"
        " boxToolClick({corner: true, suggestion: true, box: true})]"
    )
    shown = node_json(("components", "box-pick.js"), "boxToolClick", expression)
    # suggestions first (on top), then the boxes of the person, else the first corner; a placed corner closes
    assert shown == ["suggestion", "suggestion", "box", "corner", "close"]
    editor = read_component("box-editor.js")
    finish = editor[editor.index("function onFinish(s, event) {") :]
    finish = finish[: finish.index("\n}\n")]
    # only a click (no move) is asked: a drag always draws, also from inside a box
    assert 'if (done.kind === "draw" && event.type !== "pointercancel" && !moved) {' in finish
    assert "suggestionAt(done.down)" in finish and "pickSuggestion(done.down)" in finish
    assert "select(s, clickTarget(done.under, done.before))" in finish
    screen = read_box_screen()
    assert "suggestionAt: (point) => s.review.hasAt(point)" in screen
    assert "pickSuggestion: (point) => s.review.pickAt(point)" in screen
    review = read_component("box-review.js")
    pick = review[review.index("function pickAt(s, point) {") :]
    pick = pick[: pick.index("\n}\n")]
    assert "clickTarget(boxesUnder(onScreen(s), point), s.selectedId)" in pick and "s.onPick(next)" in pick
