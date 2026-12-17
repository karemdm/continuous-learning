# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "menu.js")

PAGE = """
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
const picked = [];
const build = (over = {}) => {
  const menu = mod.createMenu({
    label: "Actions for X",
    items: [
      { label: "Open", icon: "folder", onSelect: () => picked.push("open") },
      { label: "Rename", icon: "edit", onSelect: () => picked.push("rename") },
      { label: "Delete", icon: "trash", danger: true, onSelect: () => picked.push("delete") },
    ],
    ...over,
  });
  document.body.append(menu);
  return { menu, button: menu.querySelector("[aria-haspopup]"), list: menu.querySelector("ul"),
    items: menu.querySelectorAll(".menu-item") };
};
const press = (menu, name) => {
  const event = Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name });
  document.activeElement.dispatchEvent(event);
  return event;
};
"""


@needs_node
def test_the_menu_starts_closed_with_an_icon_button_named_by_its_label():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { button, list, items } = build();
        return { hidden: list.hidden, expanded: button.getAttribute("aria-expanded"), name: button.getAttribute("aria-label"),
          icon: button.classList.contains("btn-icon"), roles: items.map((i) => i.getAttribute("role")),
          danger: items.map((i) => i.classList.contains("menu-item-danger")), texts: items.map((i) => i.textContent) };
        """,
    )
    assert shown["hidden"] is True and shown["expanded"] == "false" and shown["name"] == "Actions for X"
    assert shown["icon"] is True and shown["roles"] == ["menuitem"] * 3
    assert shown["danger"] == [False, False, True] and shown["texts"] == ["Open", "Rename", "Delete"]


@needs_node
def test_a_button_with_text_shows_it_and_uses_the_variant_and_size():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { button } = build({ text: "More", variant: "primary", size: "sm" });
        return { classes: button.className, text: button.textContent, label: button.getAttribute("aria-label") };
        """,
    )
    assert shown == {"classes": "btn btn-primary btn-sm", "text": "More", "label": None}


@needs_node
def test_opening_focuses_the_first_item_and_the_button_toggles_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { button, list, items } = build();
        button.click();
        const open = { hidden: list.hidden, expanded: button.getAttribute("aria-expanded"), focus: document.activeElement === items[0] };
        button.click();
        return { open, closed: list.hidden, focus: document.activeElement === button };
        """,
    )
    assert shown["open"] == {"hidden": False, "expanded": "true", "focus": True}
    assert shown["closed"] is True and shown["focus"] is True


@needs_node
def test_arrow_home_and_end_keys_move_between_items_and_wrap():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { menu, button, items } = build();
        button.click();
        const at = () => items.indexOf(document.activeElement);
        const path = [];
        for (const name of ["ArrowDown", "ArrowDown", "ArrowDown", "ArrowUp", "End", "Home", "ArrowUp"]) {
          press(menu, name);
          path.push(at());
        }
        return path;
        """,
    )
    assert shown == [1, 2, 0, 2, 2, 0, 2]


@needs_node
def test_escape_closes_and_gives_the_focus_back_while_tab_closes_without_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { menu, button, list } = build();
        button.click();
        press(menu, "Escape");
        const escaped = { hidden: list.hidden, focus: document.activeElement === button };
        button.click();
        press(menu, "Tab");
        return { escaped, tabbed: list.hidden, focus: document.activeElement === button };
        """,
    )
    assert shown["escaped"] == {"hidden": True, "focus": True}
    assert shown["tabbed"] is True and shown["focus"] is False


@needs_node
def test_choosing_an_item_closes_the_menu_and_runs_its_action():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { button, list, items } = build();
        button.click();
        items[2].click();
        return { picked, hidden: list.hidden };
        """,
    )
    assert shown == {"picked": ["delete"], "hidden": True}


@needs_node
def test_a_press_outside_closes_it_but_a_press_inside_does_not():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { menu, button, list } = build();
        const outside = document.createElement("div");
        document.body.append(outside);
        button.click();
        menu.dispatchEvent(new Event("pointerdown", { bubbles: true }));
        const inside = list.hidden;
        outside.dispatchEvent(new Event("pointerdown", { bubbles: true }));
        return { inside, outside: list.hidden };
        """,
    )
    assert shown == {"inside": False, "outside": True}


@needs_node
def test_inside_a_scrolling_frame_the_list_floats_below_its_button_and_goes_back_when_closed():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const frame = document.createElement("div");
        frame.className = "table-frame";
        document.body.append(frame);
        const { menu, button, list } = build();
        frame.append(menu);
        button.rect = { left: 900, top: 100, right: 940, bottom: 130, width: 40, height: 30 };
        button.click();
        const open = { position: list.style.position, end: list.style.insetInlineEnd, top: list.style.insetBlockStart };
        button.click();
        return { open, closedPosition: list.style.position };
        """,
    )
    assert shown["open"] == {"position": "fixed", "end": "340px", "top": "134px"}
    assert shown["closedPosition"] == ""
