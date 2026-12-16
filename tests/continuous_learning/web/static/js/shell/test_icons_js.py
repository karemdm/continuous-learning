from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "icons.js")


@needs_node
def test_an_icon_is_a_decorative_svg_on_a_24_grid_drawn_with_the_text_colour():
    seen = dom_run(
        MODULE,
        """
const svg = mod.icon("plus");
const attr = (name) => svg.getAttribute(name);
return {
  tag: svg.tagName, classes: [...svg.classList], box: attr("viewBox"), size: [attr("width"), attr("height")],
  fill: attr("fill"), stroke: attr("stroke"), hidden: attr("aria-hidden"), focusable: attr("focusable"),
  paths: svg.children.map((child) => child.tagName),
};
""",
    )
    assert seen["tag"] == "SVG"
    assert seen["classes"] == ["icon"]
    assert (seen["box"], seen["size"]) == ("0 0 24 24", ["24", "24"])
    assert (seen["fill"], seen["stroke"]) == ("none", "currentColor")
    assert (seen["hidden"], seen["focusable"]) == ("true", "false")
    assert seen["paths"] == ["PATH"]


@needs_node
def test_different_names_draw_different_shapes():
    seen = dom_run(
        MODULE,
        """
const names = ["plus", "trash", "check", "close", "upload", "download", "image", "tag"];
return names.map((name) => mod.icon(name).firstElementChild.getAttribute("d"));
""",
    )
    assert all(seen)
    assert len(set(seen)) == len(seen)


@needs_node
def test_an_unknown_name_draws_the_folder_instead_of_nothing():
    seen = dom_run(
        MODULE,
        """
const d = (name) => mod.icon(name).firstElementChild.getAttribute("d");
return { unknown: d("no-such-icon"), folder: d("folder"), plus: d("plus") };
""",
    )
    assert seen["unknown"] == seen["folder"]
    assert seen["unknown"] != seen["plus"]


@needs_node
def test_every_call_builds_a_new_element():
    seen = dom_run(
        MODULE,
        """
const first = mod.icon("edit");
const second = mod.icon("edit");
first.setAttribute("class", "icon big");
return { same: first === second, other: second.getAttribute("class") };
""",
    )
    assert seen == {"same": False, "other": "icon"}
