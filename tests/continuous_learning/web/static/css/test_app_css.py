import re

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_static_files_are_checked_again_before_reuse(client):
    first = client.get("/static/css/app.css")
    assert first.headers["cache-control"] == "no-cache"
    again = client.get("/static/css/app.css", headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 304


def test_script_focused_headings_draw_no_ring_and_the_keyboard_ring_is_focus_visible_only():
    sheets = {path.name: path.read_text(encoding="utf-8") for path in (STATIC_DIR / "css").glob("*.css")}
    app = sheets["app.css"]
    assert 'h1[tabindex="-1"]:focus, h2[tabindex="-1"]:focus, .page:focus' in app
    assert ".page:focus { outline: none; box-shadow: none; }" in app
    assert ":focus:not(:focus-visible) { outline: none; }" in app
    assert ":focus-visible { outline: var(--focus-ring); outline-offset: 2px;" in app
    assert "box-shadow: var(--focus-halo); }" in app
    assert "h1:focus-visible" not in app
    # no plain :focus rule may draw a ring (a mouse click or a script focus would then show a box)
    for name, css in sheets.items():
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
            if re.search(r":focus(?![-\w(])", selector) and ":focus-visible" not in selector:
                assert not re.search(r"\b(outline|box-shadow)\s*:(?!\s*none)", body), (name, selector)


def test_the_app_settings_cards_share_the_whole_width_and_stack_on_a_phone():
    """The cards were a 40 rem column on the left of a wide screen."""
    css = read_static("css", "app.css")
    line = next(row for row in css.splitlines() if row.startswith(".cards-column"))
    assert "repeat(auto-fit, minmax(min(100%, 24rem), 1fr))" in line and "40rem" not in line
    assert ".cards-column > #pace-card { grid-row: span 2; }" in css, (
        "Appearance and API stack beside the tall card"
    )


def test_settings_cards_wrap_long_text_instead_of_scrolling_sideways():
    css = read_static("css", "app.css")
    assert ".cards > .card { min-inline-size: 0; }" in css
    assert ".storage-row { grid-template-columns: minmax(0, 1fr); }" in css, (
        "1fr alone lets a long name widen the phone"
    )
    wrapped = re.search(r"([^{}]*\.storage-block p[^{}]*)\{[^}]*overflow-wrap: anywhere", css)
    assert wrapped and ".cards code" in wrapped.group(1) and ".storage-row details p" in wrapped.group(1)
    # a long detail beside the name never squeezes the name to one letter per line
    assert "grid-template-columns: minmax(min(12rem, 100%), 1fr) auto auto;" in css
    assert re.search(r"\.env-facts dd \{[^}]*overflow-wrap: anywhere", css)
    # a long name takes at most half the width: on a phone its value was squeezed to a few pixels
    facts = css + read_static("css", "models.css")
    for name in (".env-facts", ".facts"):
        assert f"{name} {{ display: grid; grid-template-columns: fit-content(50%) minmax(0, 1fr);" in facts


def test_every_dialog_button_is_44_px_high_on_phones():
    # the shared dialog style kept the 40 px desktop size on phones
    app = (STATIC_DIR / "css" / "app.css").read_text(encoding="utf-8")
    phone = app.split("@media (max-width: 767px) {", 1)[1].split("\n}", 1)[0]
    assert ".dialog .btn:not(.btn-link) { min-block-size: var(--hit-min); }" in phone


def test_on_touch_the_info_button_the_crumbs_and_the_link_buttons_are_at_least_24_px():
    # WCAG 2.5.8 (24 px) for a 16 px info button, 19 px crumbs and 18 px link buttons
    css = ("css",)
    assert "@media (pointer: coarse), (max-width: 767px) { .btn-link { min-block-size: 24px;" in read_static(
        *css, "app.css"
    )
    assert ".auto-info { inline-size: 24px; block-size: 24px; }" in read_static(*css, "label-learn.css")
    assert ".crumb a { display: inline-flex; align-items: center; min-block-size: 24px; }" in read_static(
        *css, "shell.css"
    )


def test_the_buttons_of_an_empty_state_share_a_row_and_its_link_lines_up_with_the_text():
    css = read_static("css", "app.css")
    assert (
        ".empty-actions { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }" in css
    )
    assert ".empty > .btn-link { padding-inline: 0; }" in css


def test_a_path_wraps_whole_beside_its_copy_button():
    app = read_static("css", "app.css")
    assert ".path-line { display: flex; flex-wrap: wrap;" in app
    assert "overflow-wrap: anywhere" in app[app.index(".path-text {") :].split("}")[0]
    assert (
        "text-overflow" not in app[app.index(".path-line {") : app.index(".toasts {")]
    )  # never cut with an ellipsis


def test_a_dialog_without_footer_buttons_shows_no_empty_footer_strip():
    assert ".dialog-foot:empty { display: none; }" in read_static("css", "app.css")


def test_a_paragraph_in_a_grid_with_a_gap_takes_no_margin_of_its_own():
    css = read_static("css", "app.css")
    assert "> p { margin-block-start: 0; }" in css
    assert ".eval-measure, .eval-reference, .eval-matrix" in css


def test_a_link_without_a_class_takes_the_brand_colour_in_every_theme():
    css = read_static("css", "app.css")
    assert "\na { color: var(--brand); }" in css


def test_a_narrow_toast_puts_its_buttons_under_the_message_instead_of_squeezing_it():
    app = read_static("css", "app.css")
    toast = app[app.index(".toast {") : app.index("}", app.index(".toast {"))]
    assert "flex-wrap: wrap;" in toast
    assert ".toast-message { flex: 1 1 10rem;" in app


def test_the_component_lists_draw_one_divider_between_them_and_the_search_box_keeps_its_gap():
    app = read_static("css", "app.css")
    assert ".component-row:last-child { border-block-end: 0; }" in app
    assert "[data-component-search] { margin-block-start: var(--space-3); }" in app


def test_a_chosen_segment_chip_or_toggle_has_one_look_and_keeps_its_weight():
    """Segments, chips, toggles and sizes each showed "chosen" in another way, often on the same screen."""
    css = read_static("css", "app.css")
    segment = css[
        css.index('.segmented > button:is([aria-pressed="true"], [aria-checked="true"]) {') :
    ].split("}")[0]
    chip = css[css.index('button.chip[aria-pressed="true"] {') :].split("}")[0]
    toggle = css[css.index('.btn[aria-pressed="true"] {') :].split("}")[0]
    for rule in (segment, chip, toggle):
        assert "var(--brand-soft)" in rule and "color: var(--brand);" in rule and "font-weight" not in rule
    assert "box-shadow: inset 0 0 0 1px var(--brand);" in segment and "border-color: var(--brand);" in toggle
    assert (
        'button:is([aria-pressed="true"], [aria-checked="true"])::before { content: "\\2713\\00a0"; }' in css
    )
    assert '.size-control > button[aria-pressed="true"]' not in read_static("css", "data.css")
    assert '.segmented > button[aria-checked="true"]' not in read_static("css", "models.css")
