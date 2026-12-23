# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import (
    STATIC_DIR,
    needs_node,
    read_label_css,
    read_label_screen,
)

MODULE = ("components", "class-picker.js")
DIALOG_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "class-dialog.js").as_uri())

PICKER = """
const classes = (count) => Array.from({ length: count }, (_, n) => ({ id: `c${n}`, name: `class ${n}`, color: "#ff0000" }));
const key = (input, name) => input.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: name }));
const type = (picker, text) => {
  const input = picker.element.querySelector(".picker-input");
  input.value = text;
  input.dispatchEvent(new Event("input"));
  return input;
};
"""


@needs_node
def test_the_class_picker_goes_compact_above_thirty_classes():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const compact = (count) => mod.createClassPicker({ classes: classes(count), onPick() {} }).element.dataset.compact;
        return [mod.COMPACT_ABOVE, compact(30), compact(31)];
        """,
    )
    assert shown == [30, "false", "true"]
    assert '.picker[data-compact="true"]' in read_label_css()


@needs_node
def test_a_search_with_no_result_offers_to_create_the_class_only_where_creating_is_allowed():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const made = mod.createClassPicker({ classes: classes(3), onPick() {}, onCreate: async () => {} });
        type(made, "dog");
        const offered = made.element.querySelector(".picker-create")?.textContent ?? null;
        const only = mod.createClassPicker({ classes: classes(3), onPick() {} });
        type(only, "dog");
        // the dialogs of the Data screen only choose
        const dialogs = await import("""
        + DIALOG_URL
        + """);
        dialogs.openClassDialog({ projectId: "p1", title: "Pick", classes: classes(3), onPick() {} });
        type({ element: document.querySelector("dialog") }, "dog");
        return [offered, only.element.querySelector(".picker-create"), document.querySelector("dialog .picker-create")];
        """,
    )
    assert shown == ["ui.picker.create", None, None]


def test_the_label_screen_creates_a_class_from_the_picker():
    screen = read_label_screen()
    classes = STATIC_DIR.joinpath("js", "components", "label", "label-classes.js").read_text(encoding="utf-8")
    assert "onCreate: (...args) => createClass(s, ...args)" in screen and "${s.base}/classes" in classes


@needs_node
def test_the_first_enter_on_create_only_highlights_it_and_the_second_creates():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const made = [];
        const picker = mod.createClassPicker({ classes: classes(3), onPick() {}, onCreate: async (name) => { made.push(name); } });
        const status = picker.element.querySelector("[role=status]");
        const armed = () => picker.element.querySelector(".picker-create").classList.contains("is-armed");
        const input = type(picker, "dog");
        key(input, "Enter");
        const first = [armed(), status.textContent, made.length];
        type(picker, "dogs");  // typing disarms it
        const typed = armed();
        key(input, "Enter");
        key(input, "Escape");  // clearing disarms it
        type(picker, "dogs");
        const cleared = armed();
        key(input, "Enter");
        key(input, "Enter");
        await tick();
        return { first, typed, cleared, made, after: picker.hasQuery() };
        """,
    )
    # armed first, announced to a screen reader through the status line, created on the next press
    assert shown["first"] == [True, "ui.picker.create_armed", 0]
    assert shown["typed"] is False and shown["cleared"] is False
    assert shown["made"] == ["dogs"] and shown["after"] is False


@needs_node
def test_the_class_list_reserves_the_key_slot_of_every_row():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const picker = mod.createClassPicker({ classes: classes(11), onPick() {} });
        return picker.element.querySelectorAll(".picker-key").map((node) => [node.className, node.textContent]);
        """,
    )
    assert shown[0] == ["picker-key", "1"] and shown[8] == ["picker-key", "9"]
    assert shown[9:] == [["picker-key picker-key-slot", ""], ["picker-key picker-key-slot", ""]]


def test_the_empty_key_slots_and_the_keys_on_touch_are_hidden_by_the_style_sheet():
    css = read_label_css()
    assert ".picker-key-slot { visibility: hidden; }" in css
    assert "@media (pointer: coarse) { .picker-key { display: none; } }" in css
    assert "min-block-size: 44px" in css[css.index("the key badge: one slot") :]


@needs_node
def test_the_list_of_classes_has_a_name_that_follows_the_language():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const picker = mod.createClassPicker({ classes: classes(3), onPick() {} });
        const list = picker.element.querySelector(".picker-list");
        list.removeAttribute("aria-label");
        picker.refresh();
        return list.getAttribute("aria-label");
        """,
    )
    assert shown == "ui.picker.list"


@needs_node
def test_a_class_with_a_description_shows_it_in_its_tooltip():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const list = classes(10);
        list[0].description = "a small pet";
        const picker = mod.createClassPicker({ classes: list, recent: ["c0", "c1"], onPick() {} });
        const read = (node) => [node.title, node.getAttribute("aria-description")];
        return {
          option: picker.element.querySelectorAll(".picker-option").slice(0, 2).map(read),
          recent: picker.element.querySelectorAll(".picker-recent-item").map(read),
          plain: mod.classTitle({ name: "dog" }),
        };
        """,
    )
    described = ["class 0: a small pet", "a small pet"]
    assert shown["option"] == [described, ["class 1", None]]
    assert shown["recent"] == [described, ["class 1", None]]  # the list and the recent classes
    assert shown["plain"] == "dog"


@needs_node
def test_a_search_with_no_result_says_it_once_and_the_hint_follows_the_type():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const made = mod.createClassPicker({ classes: classes(3), onPick() {}, onCreate: async () => {}, createHint: "ui.boxes.picker.create_hint" });
        type(made, "zz");
        const empty = made.element.querySelector(".picker-empty");
        const plain = mod.createClassPicker({ classes: classes(3), onPick() {}, onCreate: async () => {} });
        type(plain, "zz");
        return {
          heading: made.element.querySelector(".picker-section").hidden,
          texts: [...empty.querySelectorAll("p")].map((p) => p.textContent),
          buttons: [...empty.querySelectorAll("button")].map((b) => b.getAttribute("class")),
          plain: plain.element.querySelector(".picker-create-hint").textContent,
        };
        """,
    )
    assert shown["heading"] is True
    assert shown["texts"] == ["ui.picker.none", "ui.boxes.picker.create_hint"]
    assert shown["buttons"] == ["btn btn-primary picker-create"]
    assert shown["plain"] == "ui.picker.create_hint"


@needs_node
def test_one_escape_clears_the_search_and_leaves_it_when_the_screen_asks():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        let left = 0;
        const leaving = mod.createClassPicker({ classes: classes(3), onPick() {}, onEscape: () => { left += 1; } });
        const input = type(leaving, "cla");
        key(input, "Escape");
        const once = [leaving.hasQuery(), left];
        // without it (a dialog), the first Esc only clears the text
        const staying = mod.createClassPicker({ classes: classes(3), onPick() {} });
        const other = type(staying, "cla");
        const event = Object.assign(new Event("keydown", { cancelable: true }), { key: "Escape" });
        other.dispatchEvent(event);
        return { once, cleared: staying.hasQuery(), kept: event.defaultPrevented };
        """,
    )
    assert shown == {"once": [False, 1], "cleared": False, "kept": True}


@needs_node
def test_a_class_row_toggles_not_here_and_shows_the_mark_without_picking_the_class():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const picked = [];
        const absent = [];
        const picker = mod.createClassPicker({ classes: classes(3), onPick: (item) => picked.push(item.id), onAbsent: (item) => absent.push(item.id) });
        const button = (id) => picker.element.querySelector(`.picker-absent[data-id="${id}"]`);
        const idle = [button("c0").getAttribute("aria-pressed"), button("c0").getAttribute("aria-label")];
        button("c1").click();
        picker.setAbsent(["c1"], ["c2"]);
        const row = (id) => picker.element.querySelector(`.picker-option[data-id="${id}"]`);
        return {
          idle, picked, absent,
          on: [button("c1").getAttribute("aria-pressed"), row("c1").classList.contains("is-absent"), row("c1").querySelector(".picker-count").textContent],
          boxed: [button("c2").getAttribute("aria-disabled"), button("c2").title],
          plain: mod.createClassPicker({ classes: classes(1), onPick() {} }).element.querySelectorAll(".picker-absent").length,
        };
        """,
    )
    assert shown["idle"] == ["false", "ui.picker.not_here"]
    assert shown["picked"] == [] and shown["absent"] == ["c1"]
    assert shown["on"] == ["true", True, "ui.picker.not_here_count"]
    assert shown["boxed"] == ["true", "ui.boxes.absent.has_boxes"]
    assert shown["plain"] == 0
    css = read_label_css()
    assert ".picker-option.is-absent > :not(.picker-absent) { opacity: 0.6; }" in css
    assert '.picker-absent:focus-visible, .picker-absent[aria-pressed="true"] { opacity: 1; }' in css
    assert '.picker-absent:not([aria-pressed="true"]) { inline-size: 0; min-inline-size: 0;' in css


@needs_node
def test_a_list_of_current_classes_marks_each_of_them_and_makes_the_list_multi_select():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const picker = mod.createClassPicker({ classes: classes(3), currentId: "c1", onPick() {} });
        const marked = () => [...picker.element.querySelectorAll(".picker-option")].map((row) => row.getAttribute("aria-selected"));
        const list = () => picker.element.querySelector(".picker-list").getAttribute("aria-multiselectable");
        const one = [marked(), list()];
        picker.setCurrent(["c0", "c2"]);
        const several = [marked(), list()];
        picker.setCurrent([]);
        return { one, several, none: marked() };
        """,
    )
    assert shown["one"] == [["false", "true", "false"], "false"]
    assert shown["several"] == [["true", "false", "true"], "true"]
    assert shown["none"] == ["false", "false", "false"]
