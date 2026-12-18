from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "flag-row.js")

SETUP = """
const saves = [];
const make = (over = {}) => mod.createFlagRow({
  id: "flag-note", save: async (change, failure) => { saves.push({ change, failure }); }, ...over,
});
const part = (row, selector) => row.element.querySelector(selector);
"""


@needs_node
def test_the_note_field_is_limited_has_a_placeholder_and_enter_runs_the_callback():
    script = (
        SETUP
        + """
    let entered = 0;
    const input = mod.noteInput("n1", () => { entered += 1; });
    const enter = new Event("keydown", { cancelable: true });
    enter.key = "Enter";
    input.dispatchEvent(enter);
    const other = new Event("keydown", { cancelable: true });
    other.key = "a";
    input.dispatchEvent(other);
    return {
      id: input.id, max: input.getAttribute("maxlength"), placeholder: input.placeholder,
      entered, prevented: [enter.defaultPrevented, other.defaultPrevented],
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "id": "n1",
        "max": "200",
        "placeholder": "ui.flags.note_placeholder",
        "entered": 1,
        "prevented": [True, False],
    }


@needs_node
def test_an_unflagged_image_offers_the_note_and_the_flag_button_only():
    script = (
        SETUP
        + """
    const row = make();
    row.show({ id: "i1", flag: null });
    return {
      add: part(row, ".lightbox-flag-add").hidden, remove: part(row, ".flag-remove").hidden,
      state: part(row, ".lightbox-flag-state").hidden, flagText: part(row, ".flag-add").textContent,
      label: part(row, "label").textContent,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "add": False,
        "remove": True,
        "state": True,
        "flagText": "ui.flags.flag",
        "label": "ui.flags.note_label",
    }


@needs_node
def test_a_flagged_image_shows_its_state_with_the_note_and_offers_to_unflag():
    script = (
        SETUP
        + """
    const row = make();
    row.show({ id: "i1", flag: { note: "blurry" } });
    return {
      add: part(row, ".lightbox-flag-add").hidden, remove: part(row, ".flag-remove").hidden,
      state: part(row, ".lightbox-flag-state").textContent, stateHidden: part(row,
        ".lightbox-flag-state").hidden,
      removeText: part(row, ".flag-remove").textContent,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "add": True,
        "remove": False,
        "state": "ui.flags.badge_note",
        "stateHidden": False,
        "removeText": "ui.flags.unflag",
    }


@needs_node
def test_the_description_of_the_state_can_be_replaced():
    script = (
        SETUP
        + """
    const row = make({ describe: (flag) => `Marked: ${flag.note}` });
    row.show({ id: "i1", flag: { note: "dark" } });
    return part(row, ".lightbox-flag-state").textContent;
    """
    )
    assert dom_run(MODULE, script) == "Marked: dark"


@needs_node
def test_flagging_saves_an_add_change_with_the_typed_note_for_the_shown_image():
    script = (
        SETUP
        + """
    const row = make();
    row.show({ id: "i9", flag: null });
    part(row, "input").value = "needs a second look";
    part(row, ".flag-add").click();
    await tick();
    return { change: saves[0].change, failureIsField: saves[0].failure === part(row, ".field-error") };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "change": {"kind": "add", "ids": ["i9"], "note": "needs a second look"},
        "failureIsField": True,
    }


@needs_node
def test_unflagging_saves_a_remove_change_and_enter_in_the_note_flags():
    script = (
        SETUP
        + """
    const row = make();
    row.show({ id: "i2", flag: { note: "" } });
    part(row, ".flag-remove").click();
    await tick();
    row.show({ id: "i3", flag: null });
    const enter = new Event("keydown", { cancelable: true });
    enter.key = "Enter";
    part(row, "input").dispatchEvent(enter);
    await tick();
    return saves.map((s) => s.change);
    """
    )
    found = dom_run(MODULE, script)
    assert found == [
        {"kind": "remove", "ids": ["i2"]},
        {"kind": "add", "ids": ["i3"], "note": ""},
    ]


@needs_node
def test_showing_another_image_clears_the_note_and_error_but_the_same_image_keeps_them():
    script = (
        SETUP
        + """
    const row = make();
    row.show({ id: "i1", flag: null });
    part(row, "input").value = "draft";
    part(row, ".field-error").textContent = "Could not save";
    row.show({ id: "i1", flag: null });
    const same = [part(row, "input").value, part(row, ".field-error").textContent];
    row.show({ id: "i2", flag: null });
    return { same, other: [part(row, "input").value, part(row, ".field-error").textContent] };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {"same": ["draft", "Could not save"], "other": ["", ""]}


@needs_node
def test_focus_goes_to_the_note_field_or_to_the_unflag_button_by_state():
    script = (
        SETUP
        + """
    const row = make();
    row.show({ id: "i1", flag: null });
    row.focus();
    const first = document.activeElement === part(row, "input");
    row.show({ id: "i1", flag: { note: "x" } });
    row.focus();
    return [first, document.activeElement === part(row, ".flag-remove")];
    """
    )
    assert dom_run(MODULE, script) == [True, True]


@needs_node
def test_with_no_image_the_row_shows_nothing_to_do():
    script = (
        SETUP
        + """
    const row = make();
    row.show(null);
    return [part(row, ".lightbox-flag-add").hidden, part(row, ".flag-remove").hidden];
    """
    )
    assert dom_run(MODULE, script) == [True, True]


@needs_node
def test_without_the_note_the_row_is_the_flag_button_alone_and_takes_the_focus():
    script = (
        SETUP
        + """
    const row = make({ withNote: false });
    row.show({ id: "i1", flag: null });
    row.focus();
    part(row, ".flag-add").click();
    const focused = document.activeElement === part(row, ".flag-add");
    return [part(row, "input"), part(row, "label"), focused, saves[0].change];
    """
    )
    assert dom_run(MODULE, script) == [None, None, True, {"kind": "add", "ids": ["i1"], "note": ""}]
