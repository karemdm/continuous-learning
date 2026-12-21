from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "dom.js")


@needs_node
def test_el_writes_class_text_attributes_and_skips_empty_values():
    seen = dom_run(
        MODULE,
        """
const node = mod.el("button", {
  class: "btn primary", text: "Go", type: "button", "data-id": 7, disabled: true,
  hidden: false, title: null, "aria-label": undefined,
});
return {
  tag: node.tagName, classes: [...node.classList], text: node.textContent,
  type: node.getAttribute("type"), id: node.getAttribute("data-id"),
  disabled: node.getAttribute("disabled"), hidden: node.hasAttribute("hidden"),
  title: node.hasAttribute("title"), label: node.hasAttribute("aria-label"),
};
""",
    )
    assert seen["tag"] == "BUTTON"
    assert seen["classes"] == ["btn", "primary"]
    assert (seen["text"], seen["type"], seen["id"], seen["disabled"]) == ("Go", "button", "7", "")
    assert (seen["hidden"], seen["title"], seen["label"]) == (False, False, False)


@needs_node
def test_el_adds_event_listeners_for_on_props():
    seen = dom_run(
        MODULE,
        """
const clicks = [];
const node = mod.el("button", { onclick: (event) => clicks.push(event.type) });
node.click();
node.click();
return { clicks, attribute: node.hasAttribute("onclick") };
""",
    )
    assert seen == {"clicks": ["click", "click"], "attribute": False}


@needs_node
def test_el_appends_children_and_text_and_skips_empty_children():
    seen = dom_run(
        MODULE,
        """
const inner = mod.el("b", { text: "bold" });
const node = mod.el("p", {}, "a ", inner, null, undefined, false, " z");
return { text: node.textContent, elements: node.children.length, nodes: node.childNodes.length };
""",
    )
    assert seen == {"text": "a bold z", "elements": 1, "nodes": 3}


@needs_node
def test_text_is_set_as_text_and_never_parsed_as_markup():
    seen = dom_run(
        MODULE,
        """
const node = mod.el("p", { text: "<img src=x onerror=alert(1)>" });
return { text: node.textContent, elements: node.children.length };
""",
    )
    assert seen == {"text": "<img src=x onerror=alert(1)>", "elements": 0}


@needs_node
def test_clear_removes_every_child_and_svg_builds_a_namespaced_element():
    seen = dom_run(
        MODULE,
        """
const node = mod.el("div", {}, mod.el("i"), "text", mod.el("i"));
mod.clear(node);
const line = mod.svg("line", { x1: 0, y2: 5 });
const label = mod.svg("text", {}, "hi");
const styled = mod.svg("g", { style: "--c: #f00" });
return {
  styled: styled.style.cssText, styledAttr: styled.getAttribute("style"),
  left: node.childNodes.length, x1: line.getAttribute("x1"), y2: line.getAttribute("y2"),
  empty: line.textContent, label: label.textContent,
};
""",
    )
    assert seen == {
        "styled": "--c: #f00",
        "styledAttr": None,
        "left": 0,
        "x1": "0",
        "y2": "5",
        "empty": "",
        "label": "hi",
    }


@needs_node
def test_toimage_gives_relative_coordinates_and_the_frame():
    seen = dom_run(
        MODULE,
        """
const surface = mod.el("div");
surface.rect = { left: 100, top: 50, width: 200, height: 100 };
const point = mod.toImage(surface, { clientX: 200, clientY: 150 });
const outside = mod.toImage(surface, { clientX: 0, clientY: 50 });
return { x: point.x, y: point.y, width: point.rect.width, outside: [outside.x, outside.y] };
""",
    )
    assert seen == {"x": 0.5, "y": 1, "width": 200, "outside": [-0.5, 0]}


@needs_node
def test_reducedmotion_follows_the_media_query():
    seen = dom_run(
        MODULE,
        """
const asked = [];
const plain = mod.reducedMotion();
globalThis.matchMedia = (query) => { asked.push(query); return { matches: true }; };
return { plain, reduced: mod.reducedMotion(), asked };
""",
    )
    assert seen == {"plain": False, "reduced": True, "asked": ["(prefers-reduced-motion: reduce)"]}


@needs_node
def test_flipdetails_shows_and_hides_the_details_and_says_so_on_the_button():
    seen = dom_run(
        MODULE,
        """
const more = mod.el("div", { hidden: true });
const toggle = mod.el("button");
mod.flipDetails(more, toggle);
const opened = [more.hidden, toggle.getAttribute("aria-expanded")];
mod.flipDetails(more, toggle);
return { opened, closed: [more.hidden, toggle.getAttribute("aria-expanded")] };
""",
    )
    assert seen == {"opened": [False, "true"], "closed": [True, "false"]}
