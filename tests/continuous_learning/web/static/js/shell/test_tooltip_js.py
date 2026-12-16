from tests.continuous_learning.web.page_helpers import read_static


def test_the_tooltip_shows_on_a_keyboard_focus_a_mouse_pause_and_a_long_press():
    tip = read_static("js", "shell", "tooltip.js")
    assert 'event.target.matches?.(":focus-visible")' in tip
    assert "export const HOVER_MIN_WORDS = 4;" in tip
    assert 'wordCount(owner.getAttribute("title")) >= HOVER_MIN_WORDS' in tip
    assert 'event.pointerType === "touch"' in tip and "LONG_PRESS_MS" in tip
    assert 'document.addEventListener("contextmenu", onContextMenu);' in tip


def test_the_tooltip_keeps_the_text_for_a_screen_reader_and_gives_the_title_back():
    tip = read_static("js", "shell", "tooltip.js")
    show = tip.split("export function showTip(owner)")[1].split("export function hideTip()")[0]
    assert 'owner.removeAttribute("title");' in show
    assert (
        'owner.setAttribute("aria-describedby", [state.described, TIP_ID].filter(Boolean).join(" "));' in show
    )
    assert 'state.tip.setAttribute("role", "tooltip");' in tip
    hide = tip.split("export function hideTip()")[1]
    assert 'owner.setAttribute("title", state.title);' in hide


def test_escape_dismisses_the_tooltip_and_the_pointer_can_rest_on_it():
    tip = read_static("js", "shell", "tooltip.js")
    assert 'event.key === "Escape" && state.owner' in tip
    assert 'window.addEventListener("keydown", onKeyDown, true);' in tip
    assert 'state.tip.addEventListener("pointerenter", () => clearTimeout(state.hideTimer));' in tip
    assert 'owner.closest("dialog[open]") ?? document.body' in tip


def test_the_interface_starts_the_tooltip_and_styles_it_as_a_floating_panel():
    assert "initTooltips();" in read_static("js", "main.js")
    css = read_static("css", "shell.css")
    rule = css[css.index(".tooltip {") :]
    assert "position: fixed;" in rule and "background: var(--float-bg);" in rule
    assert ".tooltip[hidden] { display: none; }" in css
