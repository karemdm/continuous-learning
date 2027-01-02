# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "data", "data-selection-more.js")

PAGE = """
const root = document.createElement("div");
const wrapper = document.createElement("div");
wrapper.id = "selection-more";
const toggle = document.createElement("button");
toggle.id = "selection-more-toggle";
toggle.setAttribute("aria-expanded", "false");
const list = document.createElement("ul");
list.id = "selection-more-list";
list.hidden = true;
wrapper.append(toggle, list);
root.append(wrapper);
document.body.append(root);
const s = { q: (selector) => root.querySelector(selector), signal: new AbortController().signal };
const action = (id) => {
  const button = document.createElement("button");
  button.id = id;
  button.className = "btn btn-secondary btn-sm";
  return button;
};
"""


@needs_node
def test_an_action_joins_the_list_as_a_menu_item_and_the_toggle_opens_and_closes_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.wireSelectionMore(s);
        const first = action("a");
        mod.addToMore(s, first);
        toggle.click();
        const opened = { hidden: list.hidden, expanded: toggle.getAttribute("aria-expanded") };
        toggle.click();
        return { opened, closed: { hidden: list.hidden, expanded: toggle.getAttribute("aria-expanded") },
                 role: first.getAttribute("role"), classes: first.className, items: list.children.length };
        """,
    )
    assert shown["opened"] == {"hidden": False, "expanded": "true"}
    assert shown["closed"] == {"hidden": True, "expanded": "false"}
    assert shown["role"] == "menuitem"
    assert shown["classes"] == "menu-item"
    assert shown["items"] == 1


@needs_node
def test_choosing_an_item_closes_the_list():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.wireSelectionMore(s);
        const item = action("a");
        mod.addToMore(s, item);
        toggle.click();
        item.click();
        return list.hidden;
        """,
    )
    assert shown is True
