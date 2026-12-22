import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_box_screen

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_enter_accepts_the_selected_suggestion_whatever_the_tool_and_adds_a_box_only_with_nothing_to_answer():
    """With the Box tool (the default) Enter added a stray box instead of accepting."""
    expression = (
        "[enterAction({suggestion: true, boxSelected: false, tool: 'box'}),"
        " enterAction({suggestion: true, boxSelected: false, tool: 'select'}),"
        " enterAction({suggestion: false, boxSelected: false, tool: 'box'}),"
        " enterAction({suggestion: true, boxSelected: true, tool: 'box'}),"
        " enterAction({suggestion: false, boxSelected: false, tool: 'select'})]"
    )
    shown = node_json(("components", "boxes", "box-keys.js"), "enterAction", expression)
    assert shown == ["accept", "accept", "add", "add", None]
    screen = read_box_screen()
    # the Correct state keeps the suggestion active, so Enter accepts the moved box as corrected
    assert (
        '(isEnter(event) && !event.shiftKey && enter(s) === "accept")' in screen
        and 'enter(s) === "add"' in screen
    )
    assert 's.editor.tool() !== "box"' not in screen


@needs_node
def test_mark_complete_waits_while_a_suggestion_of_the_image_has_no_answer():
    """Complete left the suggestion pending, so the image was complete and still in To review."""
    expression = (
        "[completeBlocker(true, {shown: 1, total: 1}), completeBlocker(true, {shown: 0, total: 2}),"
        " completeBlocker(true, {shown: 0, total: 0}), completeBlocker(false, {shown: 1, total: 1}),"
        " completeBlocker(true, {shown: 2, total: 2, acceptable: 2}),"
        " completeBlocker(true, {shown: 2, total: 2, acceptable: 1})]"
    )
    shown = node_json(("components", "boxes", "box-keys.js"), "completeBlocker", expression)
    assert shown == ["shown", "hidden", None, None, "likely", "shown"]
    screen = read_box_screen()
    assert "completeBlocker(complete, tally)" in screen
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for blocker in ("shown", "hidden"):
            for form in ("one", "other"):
                assert "{count}" in words[f"ui.boxes.complete.pending.{blocker}.{form}"]
        for part in ("title", "body"):
            assert "{count}" in words[f"ui.boxes.complete.rest.{part}.other"]
