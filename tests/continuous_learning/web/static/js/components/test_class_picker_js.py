import re

from tests.continuous_learning.web.page_helpers import read_label_css, read_label_screen, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_class_picker_goes_compact_above_thirty_classes_in_script_and_stylesheet():
    script = (STATIC_DIR / "js" / "components" / "class-picker.js").read_text(encoding="utf-8")
    threshold = re.search(r"COMPACT_ABOVE = (\d+)", script)
    assert threshold is not None and int(threshold.group(1)) == 30
    assert "dataset.compact = String(classes.length > COMPACT_ABOVE)" in script
    css = read_label_css()
    assert '.picker[data-compact="true"]' in css


def test_a_search_with_no_result_offers_to_create_the_class_on_the_label_screen_only():
    picker = read_static("js", "components", "class-picker.js")
    assert "onCreate" in picker and "ui.picker.create" in picker
    screen = read_label_screen()
    assert "onCreate: (...args) => createClass(s, ...args)" in screen and "${s.base}/classes" in screen
    # the dialogs of the Data screen only choose
    assert "onCreate" not in read_static("js", "components", "class-dialog.js")


def test_the_first_enter_on_create_only_highlights_it_and_the_second_creates():
    picker = read_static("js", "components", "class-picker.js")
    enter = picker[picker.index("function onEnter(s)") : picker.index("function onKey(s, event)")]
    assert "if (s.armed)" in enter and "create(s);" in enter and "s.armed = true;" in enter
    # armed first, created on the next press
    assert enter.index("s.armed = true;") > enter.index("if (s.armed)")
    assert picker.count("armed = false;") >= 3  # typing, clearing and creating all disarm it
    assert "ui.picker.create_armed" in picker  # announced to a screen reader through the status line


def test_the_class_list_reserves_the_key_slot_of_every_row_and_hides_the_keys_on_touch():
    picker = read_static("js", "components", "class-picker.js")
    assert "picker-key-slot" in picker
    css = read_label_css()
    assert ".picker-key-slot { visibility: hidden; }" in css
    assert "@media (pointer: coarse) { .picker-key { display: none; } }" in css
    assert "min-block-size: 44px" in css[css.index("the key badge: one slot") :]


def test_the_list_of_classes_has_a_name_that_follows_the_language():
    picker = read_static("js", "components", "class-picker.js")
    render = picker[picker.index('input.setAttribute("placeholder"') :]
    assert 's.list.setAttribute("aria-label", t("ui.picker.list"))' in render


def test_a_class_with_a_description_shows_it_in_its_tooltip():
    picker = read_static("js", "components", "class-picker.js")
    assert "return item.description ? `${item.name}: ${item.description}` : item.name;" in picker
    assert picker.count("title: classTitle(item)") == 2  # the list and the recent classes
    assert picker.count('"aria-description": item.description || null') == 2
