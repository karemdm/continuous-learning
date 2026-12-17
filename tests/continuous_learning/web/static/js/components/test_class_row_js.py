from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "class-row.js")

SETUP = """
const setAttribute = Element.prototype.setAttribute;
Element.prototype.setAttribute = function (name, value) {
  setAttribute.call(this, name, value);
  if (name === "value") this.value = String(value);
};
const log = [];
const handlers = {
  describe: (item) => log.push(["describe", item.id]),
  recolor: (item) => log.push(["recolor", item.id]),
  move: (item, step) => log.push(["move", item.id, step]),
  remove: (item) => log.push(["remove", item.id]),
  rename: async (item, name) => { log.push(["rename", item.id, name]); return renameAnswer; },
  firstReserved: false,
};
let renameAnswer = null;
const item = { id: "c1", name: "Cat", color: "#ff0000", description: "" };
const reserved = { id: "r1", name: "Unknown", color: "#888888", reserved: true };
const stage = document.createElement("ul");
const build = (it = item, index = 1, total = 3, images = 12, over = {}) => {
  const row = mod.classRow(it, index, total, images, { ...handlers, ...over });
  stage.replaceChildren(row);
  return row;
};
const key = (target, name) => {
  const event = new Event("keydown", { bubbles: true, cancelable: true });
  event.key = name;
  target.dispatchEvent(event);
  return event;
};
const edit = (row) => {
  row.querySelector(".class-name").click();
  return row.querySelector(".class-name-input");
};
"""


@needs_node
def test_a_class_row_shows_its_colour_name_image_count_and_actions():
    script = (
        SETUP
        + """
    const row = build(item, 1, 3, 1234);
    return {
      id: row.dataset.class, color: row.style.cssText, name: row.querySelector(".class-name").textContent,
      images: row.querySelector(".class-images").textContent.replace(/[.,]/g, ""),
      actions: row.querySelectorAll(".class-actions button").length,
        reserved: row.classList.contains("is-reserved"),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "id": "c1",
        "color": "--c: #ff0000",
        "name": "Cat",
        "images": "1234",
        "actions": 4,
        "reserved": False,
    }


@needs_node
def test_an_unknown_image_count_is_shown_as_a_dash_and_a_description_is_added_under_the_name():
    script = (
        SETUP
        + """
    const row = build({ ...item, description: "House cats" }, 1, 3, null);
    return [row.querySelector(".class-images").textContent,
      row.querySelector(".class-description").textContent];
    """
    )
    assert dom_run(MODULE, script) == ["–", "House cats"]


@needs_node
def test_the_buttons_call_the_handlers_with_the_class_and_the_direction():
    script = (
        SETUP
        + """
    const row = build();
    row.querySelector(".class-color").click();
    row.querySelector('[data-move="up"]').click();
    row.querySelector('[data-move="down"]').click();
    row.querySelector(".btn-ghost-danger").click();
    row.querySelector('.class-actions button[aria-label="ui.class.describe"]').click();
    return log;
    """
    )
    assert dom_run(MODULE, script) == [
        ["recolor", "c1"],
        ["move", "c1", -1],
        ["move", "c1", 1],
        ["remove", "c1"],
        ["describe", "c1"],
    ]


@needs_node
def test_the_first_row_cannot_move_up_and_the_last_cannot_move_down():
    script = (
        SETUP
        + """
    const state = (row) => [row.querySelector('[data-move="up"]').disabled,
      row.querySelector('[data-move="down"]').disabled];
    return { first: state(build(item, 0, 3)), middle: state(build(item, 1, 3)), last: state(build(item, 2,
      3)) };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {"first": [True, False], "middle": [False, False], "last": [False, True]}


@needs_node
def test_a_row_right_below_a_reserved_first_class_cannot_move_up_either():
    script = (
        SETUP
        + """
    const up = (row) => row.querySelector('[data-move="up"]').disabled;
    return [up(build(item, 1, 3, 1, { firstReserved: true })), up(build(item, 2, 3, 1,
      { firstReserved: true }))];
    """
    )
    assert dom_run(MODULE, script) == [True, False]


@needs_node
def test_a_reserved_class_is_locked_and_can_only_be_recoloured_and_described():
    script = (
        SETUP
        + """
    const row = build(reserved, 0, 3, 5);
    row.querySelector(".class-color").click();
    return {
      reserved: row.classList.contains("is-reserved"), lock: row.querySelectorAll(".class-lock").length,
      renamable: row.querySelector("button.class-name") !== null,
        buttons: row.querySelectorAll(".class-actions button").length,
      hint: row.querySelector(".class-hint").textContent, log,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "reserved": True,
        "lock": 1,
        "renamable": False,
        "buttons": 1,
        "hint": "ui.class.reserved_hint",
        "log": [["recolor", "r1"]],
    }


@needs_node
def test_clicking_the_name_opens_an_edit_field_holding_the_name_and_enter_saves_it():
    script = (
        SETUP
        + """
    const row = build();
    const input = edit(row);
    const before = { value: input.value, focused: document.activeElement === input };
    input.value = "Kitten";
    const enter = key(input, "Enter");
    await tick();
    return { before, log, prevented: enter.defaultPrevented };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "before": {"value": "Cat", "focused": True},
        "log": [["rename", "c1", "Kitten"]],
        "prevented": True,
    }


@needs_node
def test_a_name_left_unchanged_is_not_sent_and_the_button_comes_back():
    script = (
        SETUP
        + """
    const row = build();
    const input = edit(row);
    input.value = "  Cat ";
    key(input, "Enter");
    await tick();
    return { log, button: row.querySelector("button.class-name") !== null,
      field: row.querySelector("input") !== null };
    """
    )
    assert dom_run(MODULE, script) == {"log": [], "button": True, "field": False}


@needs_node
def test_escape_cancels_the_edit_without_saving():
    script = (
        SETUP
        + """
    const row = build();
    const input = edit(row);
    input.value = "Other";
    key(input, "Escape");
    input.dispatchEvent(new Event("blur"));
    await tick();
    return { log, button: row.querySelector("button.class-name").textContent };
    """
    )
    assert dom_run(MODULE, script) == {"log": [], "button": "Cat"}


@needs_node
def test_a_refused_name_is_shown_under_the_field_which_stays_open_and_marked_invalid():
    script = (
        SETUP
        + """
    renameAnswer = "That name is taken";
    const row = build();
    const input = edit(row);
    input.value = "Dog";
    key(input, "Enter");
    await tick();
    return {
      error: row.querySelector(".field-error").textContent, invalid: input.getAttribute("aria-invalid"),
      open: row.querySelector(".class-name-input") === input, focused: document.activeElement === input,
    };
    """
    )
    assert dom_run(MODULE, script) == {
        "error": "That name is taken",
        "invalid": "true",
        "open": True,
        "focused": True,
    }


@needs_node
def test_leaving_the_field_saves_once_and_an_accepted_rename_is_not_saved_again():
    script = (
        SETUP
        + """
    const row = build();
    const input = edit(row);
    input.value = "Kitten";
    input.dispatchEvent(new Event("blur"));
    input.dispatchEvent(new Event("blur"));
    await tick();
    input.dispatchEvent(new Event("blur"));
    await tick();
    return log;
    """
    )
    assert dom_run(MODULE, script) == [["rename", "c1", "Kitten"]]
