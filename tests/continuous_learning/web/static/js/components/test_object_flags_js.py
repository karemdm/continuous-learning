# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "object-flags.js")

PAGE = """
const words = (key) => key.replace("ui.boxes.flags.", "");
"""


@needs_node
def test_only_the_flags_that_are_on_are_read_from_a_stored_object():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        return [mod.flagsRead({ occluded: true, truncated: false, difficult: "yes" }), mod.flagsRead({}),
          mod.flagsRead({ truncated: true, difficult: true }), mod.FLAG_NAMES];
        """,
    )
    assert shown == [
        {"occluded": True},
        {},
        {"truncated": True, "difficult": True},
        ["occluded", "truncated", "difficult"],
    ]


@needs_node
def test_the_body_always_carries_all_three_flags_as_booleans():
    shown = dom_run(MODULE, "return [mod.flagBody({ occluded: true }), mod.flagBody({})];")
    assert shown == [
        {"occluded": True, "truncated": False, "difficult": False},
        {"occluded": False, "truncated": False, "difficult": False},
    ]


@needs_node
def test_a_flag_set_is_kept_and_a_flag_turned_off_is_dropped_without_changing_the_original():
    shown = dom_run(
        MODULE,
        """
        const item = { id: "b1", occluded: true };
        const on = mod.withFlag(item, "difficult", true);
        const off = mod.withFlag(on, "occluded", false);
        return { on, off, item, same: mod.withFlag({ id: "x" }, "occluded", false) };
        """,
    )
    assert shown["on"] == {"id": "b1", "occluded": True, "difficult": True}
    assert shown["off"] == {"id": "b1", "difficult": True}
    assert shown["item"] == {"id": "b1", "occluded": True} and shown["same"] == {"id": "x"}


@needs_node
def test_the_flags_text_lists_names_or_one_letter_marks_and_is_empty_for_none():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const item = { occluded: true, difficult: true };
        return [mod.flagsText(item, words), mod.flagsText(item, words, true), mod.flagsText({}, words), mod.flagsText({}, words, true)];
        """,
    )
    assert shown == ["occluded, difficult", "mark_occluded mark_difficult", "", ""]


@needs_node
def test_the_group_shows_the_flags_of_the_selected_object_and_tells_which_box_was_ticked():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const toggles = [];
        const box = mod.createFlagBox({ words, onToggle: (...args) => toggles.push(args) });
        const start = box.element.hidden;
        box.show({ id: "b7", kind: "box", truncated: true });
        const inputs = box.element.querySelectorAll("input");
        const state = { hidden: box.element.hidden, checked: inputs.map((i) => i.checked),
          title: box.element.querySelector("legend").textContent, word: box.element.querySelector('[data-word="difficult"]').textContent };
        inputs[0].checked = true;
        inputs[0].dispatchEvent(new Event("change"));
        return { start, state, toggles };
        """,
    )
    assert shown["start"] is True
    assert shown["state"] == {
        "hidden": False,
        "checked": [False, True, False],
        "title": "title",
        "word": "difficult",
    }
    assert shown["toggles"] == [["b7", "occluded", True]]


@needs_node
def test_a_mask_or_no_selection_hides_the_group_and_ticking_then_does_nothing():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const toggles = [];
        const box = mod.createFlagBox({ words, onToggle: (...args) => toggles.push(args) });
        box.show({ id: "m1", kind: "mask" });
        const mask = box.element.hidden;
        box.show({ id: "b1", kind: "box" });
        box.show(null);
        const none = box.element.hidden;
        const input = box.element.querySelector("input");
        input.checked = true;
        input.dispatchEvent(new Event("change"));
        return { mask, none, toggles };
        """,
    )
    assert shown == {"mask": True, "none": True, "toggles": []}
