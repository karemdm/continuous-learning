from tests.continuous_learning.web.page_helpers import read_box_screen, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_draw_mode_is_a_full_screen_state_for_a_finger_with_its_own_bars_and_way_out():
    mode = read_static("js", "components", "draw-mode.js")
    # offered under 768 px and on a coarse pointer up to 1099 px; one history entry the back gesture takes
    assert 'DRAW_QUERY = "(max-width: 767px), (pointer: coarse) and (max-width: 1099px)"' in mode
    assert "window.history.pushState({ draw: true }" in mode and 'addEventListener("popstate"' in mode
    for slot in ("draw-tool", "draw-class", "draw-undo", "draw-complete", "draw-done"):
        assert slot in mode, slot
    css = read_static("css", "draw.css")
    assert "@media (max-width: 767px), (pointer: coarse) and (max-width: 1099px)" in css
    assert "block-size: 100dvh;" in css and "env(safe-area-inset-bottom" in css
    assert "overscroll-behavior: none" in css
    assert "min-block-size: 44px" in css
    screen = read_box_screen()
    assert "onDoubleTap: () => !s.draw.isOpen() && s.draw.open()" in screen
    assert "if (!s.draw.isOpen()) {\n    s.queue.move(step);\n  }" in screen  # no swipe while drawing
    assert "s.draw.close()" in screen  # Esc leaves when nothing else is to be cancelled
    base = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    assert "/static/css/draw.css" in base
