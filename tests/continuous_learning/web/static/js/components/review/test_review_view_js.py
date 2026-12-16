from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "review-view.js")

REVIEW = """
const classes = { c1: { id: "c1", name: "Crack", color: "#ff0000" } };
const s = {
  shape: {
    classIdOf: (_, item) => item.class_id,
    describe: (_, item) => `suggestion ${item.id}`,
  },
  classOf: (id) => classes[id] ?? null,
  selectedId: null,
  hoverId: null,
  isolatedClass: null,
  edits: new Set(),
};
const item = (extra = {}) => ({ id: "sg1", class_id: "c1", level: "likely", ...extra });
"""


@needs_node
def test_place_puts_a_relative_box_over_the_image_in_percent():
    style = dom_run(
        MODULE,
        """
const node = document.createElement("div");
mod.place(node, [0.1, 0.25, 0.5, 0.125]);
return { left: node.style.left, top: node.style.top, width: node.style.width, height: node.style.height };
""",
    )

    assert style == {"left": "10%", "top": "25%", "width": "50%", "height": "12.5%"}


@needs_node
def test_a_suggestion_node_carries_its_id_level_and_description():
    node = dom_run(
        MODULE,
        REVIEW
        + """
const node = mod.suggestionNode(s, item());
return {
  id: node.dataset.sg, role: node.getAttribute("role"), label: node.getAttribute("aria-label"),
  title: node.title, classes: [...node.classList],
};
""",
    )

    assert node["id"] == "sg1"
    assert node["role"] == "img"
    assert node["label"] == node["title"] == "suggestion sg1"
    assert node["classes"] == ["sg-box", "is-likely"]


@needs_node
def test_a_suggestion_node_has_the_dashed_outline_the_tag_and_the_tick():
    parts = dom_run(
        MODULE,
        REVIEW
        + """
const node = mod.suggestionNode(s, item());
const line = node.querySelector(".sg-line");
return {
  rects: line.children.map((r) => r.getAttribute("class")),
  tag: node.querySelector(".sg-tag").children.length > 0,
  tick: node.querySelector(".sg-tick").style.cssText,
  hidden: line.getAttribute("aria-hidden"),
};
""",
    )

    assert parts["rects"] == ["sg-white", "sg-black", "sg-dash"]
    assert parts["tag"] is True
    assert "#ff0000" in parts["tick"]
    assert parts["hidden"] == "true"


@needs_node
def test_the_state_of_the_suggestion_shows_in_its_classes():
    classes = dom_run(
        MODULE,
        REVIEW
        + """
s.selectedId = "sg1";
s.edits.add("sg1");
const node = mod.suggestionNode(s, item({ pending: true }), " sg-mask");
const hovered = (() => { s.selectedId = null; s.edits.clear(); s.hoverId = "sg1";
  return [...mod.suggestionNode(s, item({ level: "uncertain" })).classList]; })();
return { node: [...node.classList], hovered };
""",
    )

    assert classes["node"] == [
        "sg-box",
        "sg-mask",
        "is-likely",
        "is-selected",
        "is-pending",
        "is-edited",
    ]
    assert classes["hovered"] == ["sg-box", "is-uncertain", "is-hovered"]


@needs_node
def test_a_suggestion_of_another_class_is_set_apart_when_one_class_is_isolated():
    shown = dom_run(
        MODULE,
        REVIEW
        + """
s.isolatedClass = "c2";
const apart = mod.suggestionNode(s, item()).classList.contains("is-apart");
s.isolatedClass = "c1";
const same = mod.suggestionNode(s, item()).classList.contains("is-apart");
return { apart, same };
""",
    )

    assert shown == {"apart": True, "same": False}


@needs_node
def test_a_suggestion_of_an_unknown_class_gets_the_default_tick_color():
    tick = dom_run(
        MODULE,
        REVIEW
        + """
const node = mod.suggestionNode(s, item({ class_id: "gone" }));
return node.querySelector(".sg-tick").style.cssText;
""",
    )

    assert "--suggest-on-canvas" in tick
