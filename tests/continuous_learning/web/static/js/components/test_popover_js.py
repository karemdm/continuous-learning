# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "popover.js")

PAGE = """
globalThis.HTMLInputElement = class { static [Symbol.hasInstance](node) { return node?.tagName === "INPUT"; } };
const log = [];
const build = () => {
  const wrapper = document.createElement("div");
  const button = document.createElement("button");
  const panel = document.createElement("div");
  panel.hidden = true;
  const items = ["one", "two", "three"].map((name) => {
    const item = document.createElement("button");
    item.className = "popover-item";
    item.textContent = name;
    return item;
  });
  const field = document.createElement("input");
  field.className = "popover-item";
  panel.append(...items, field);
  wrapper.append(button, panel);
  document.body.append(wrapper);
  const popover = mod.createPopover({ wrapper, button, panel, onOpen: () => log.push("open"), onClose: () => log.push("close") });
  return { wrapper, button, panel, items, field, popover };
};
const key = (wrapper, name) => {
  const event = Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name });
  document.activeElement.dispatchEvent(event);
  return event.defaultPrevented;
};
"""


@needs_node
def test_the_button_opens_the_panel_fills_it_and_focuses_the_first_item_and_toggles_it_closed():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { button, panel, items, popover } = build();
        const start = { hidden: panel.hidden, expanded: button.getAttribute("aria-expanded"), open: popover.isOpen() };
        button.click();
        const open = { hidden: panel.hidden, expanded: button.getAttribute("aria-expanded"), isOpen: popover.isOpen(),
          focus: document.activeElement === items[0] };
        button.click();
        return { start, open, closed: panel.hidden, focus: document.activeElement === button, log };
        """,
    )
    assert shown["start"] == {"hidden": True, "expanded": "false", "open": False}
    assert shown["open"] == {"hidden": False, "expanded": "true", "isOpen": True, "focus": True}
    assert shown["closed"] is True and shown["focus"] is True and shown["log"] == ["open", "close"]


@needs_node
def test_open_and_close_can_be_called_directly_and_closing_a_closed_panel_does_nothing():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { popover } = build();
        popover.close(false);
        popover.open();
        popover.close(false);
        popover.close(false);
        return log;
        """,
    )
    assert shown == ["open", "close"]


@needs_node
def test_arrow_keys_move_between_items_wrapping_and_home_end_jump_except_in_a_text_field():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { wrapper, button, items, field, popover } = build();
        popover.open();
        const all = [...items, field];
        const path = [];
        for (const name of ["ArrowDown", "ArrowUp", "Home", "End", "ArrowDown"]) {
          key(wrapper, name);
          path.push(all.indexOf(document.activeElement));
        }
        field.focus();
        const homeInField = key(wrapper, "Home");
        return { path, homeInField, still: document.activeElement === field };
        """,
    )
    assert shown == {"path": [1, 0, 0, 3, 0], "homeInField": False, "still": True}


@needs_node
def test_escape_closes_and_returns_the_focus_to_the_button():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { wrapper, button, panel, popover } = build();
        popover.open();
        const handled = key(wrapper, "Escape");
        return { handled, hidden: panel.hidden, focus: document.activeElement === button };
        """,
    )
    assert shown == {"handled": True, "hidden": True, "focus": True}


@needs_node
def test_a_press_or_the_focus_leaving_outside_closes_it_but_inside_does_not():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { wrapper, button, panel, items, popover } = build();
        const outside = document.createElement("button");
        document.body.append(outside);
        popover.open();
        wrapper.dispatchEvent(new Event("pointerdown", { bubbles: true }));
        const afterInside = panel.hidden;
        const out = Object.assign(new Event("focusout", { bubbles: true }), { relatedTarget: items[1] });
        items[0].dispatchEvent(out);
        const afterMoveInside = panel.hidden;
        outside.dispatchEvent(new Event("pointerdown", { bubbles: true }));
        const afterOutside = panel.hidden;
        popover.open();
        items[0].dispatchEvent(Object.assign(new Event("focusout", { bubbles: true }), { relatedTarget: outside }));
        return { afterInside, afterMoveInside, afterOutside, afterFocusOut: panel.hidden };
        """,
    )
    assert shown == {
        "afterInside": False,
        "afterMoveInside": False,
        "afterOutside": True,
        "afterFocusOut": True,
    }


@needs_node
def test_a_button_whose_guard_refuses_does_not_open_the_panel():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const [wrapper, button, panel] = ["div", "button", "div"].map((tag) => document.createElement(tag));
        panel.hidden = true;
        wrapper.append(button, panel);
        const guarded = mod.createPopover({ wrapper, button, panel, canOpen: () => false });
        button.click();
        return { hidden: panel.hidden, open: guarded.isOpen() };
        """,
    )
    assert shown == {"hidden": True, "open": False}
