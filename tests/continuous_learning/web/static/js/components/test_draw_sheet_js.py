from tests.continuous_learning.web.page_helpers import read_box_screen, read_static


def test_the_class_sheet_of_draw_mode_has_three_detents_and_reuses_the_picker():
    sheet = read_static("js", "components", "draw-sheet.js")
    assert "export const DETENTS = [0.25, 0.6, 0.9];" in sheet and "export function nearestDetent(" in sheet
    assert (
        'role: "dialog"' in sheet and 'event.key === "Escape"' in sheet
    )  # Esc closes the sheet, not Draw mode
    mode = read_static("js", "components", "draw-mode.js")
    assert "s.sheet.open(s.picker.element, s.picker.home)" in mode  # the picker of the Classes tab, moved in
    for action in ("draw-action-class", "draw-action-duplicate", "draw-action-delete"):
        assert action in mode, action
    screen = read_box_screen()
    assert "s.draw.setPicker(s.picker.element" in screen and "s.draw.closeSheet();" in screen
    assert "selected: box !== null" in screen  # the action bar follows the selection
