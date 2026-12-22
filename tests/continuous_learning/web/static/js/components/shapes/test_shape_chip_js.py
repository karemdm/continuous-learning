from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "shape-chip.js")


@needs_node
def test_the_chip_names_the_class_and_the_place_in_the_list_not_the_class_key():
    shown = dom_run(
        MODULE,
        """
        const parts = (chip) => [...chip.children].map((part) => part.getAttribute("class"));
        const cat = { name: "cat", color: "#ff0000" };
        const second = mod.shapeChip(cat, { class_id: "c1", source: "human" }, 2);
        const loose = mod.shapeChip(undefined, { class_id: "c9" }, 0);
        return {
          second: [parts(second), second.querySelector(".box-chip-number").textContent, second.title],
          loose: [parts(loose), loose.title],
        };
        """,
    )
    assert shown["second"] == [
        ["box-chip-name", "box-chip-number", "box-chip-source"],
        "ui.boxes.shapes.number",
        "cat ui.boxes.shapes.number",
    ]
    assert shown["loose"] == [["box-chip-name", "box-chip-source"], "c9"]
