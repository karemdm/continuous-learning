# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "project-types.js")


@needs_node
def test_settings_lists_the_types_with_change_type_and_offers_the_ones_that_can_be_added():
    shown = dom_run(
        MODULE,
        """
        const host = document.createElement("section");
        host.hidden = true;
        const asked = [];
        const project = { type: "classification", typeList: [{ id: "classification", classes: [{}, {}], labeled: 3 }] };
        const catalogue = [{ id: "classification", available: true }, { id: "detection", available: true }, { id: "keypoints", available: false }];
        mod.drawTypes(host, { project, images: 6, catalogue, onAdd: (type) => asked.push(["add", type]), onChange: (type) => asked.push(["change", type]) });
        host.querySelector(".type-change").click();
        const add = host.querySelector(".type-offer button");
        add.click();
        const busy = add.disabled;
        await new Promise((resolve) => setTimeout(resolve, 0));
        const rows = host.querySelectorAll("tbody tr").map((row) => row.querySelector("th").textContent);
        const offers = host.querySelectorAll(".type-offer-name").map((name) => name.textContent);
        return [host.hidden, rows, offers, asked, [busy, add.disabled], host.querySelectorAll("thead th").length];
        """,
    )
    hidden, rows, offers, asked, disabled, columns = shown
    assert hidden is False and rows == ["ui.type.classification.chip"]
    assert offers == ["ui.type.detection.chip"]
    assert ["change", "classification"] in asked and ["add", "detection"] in asked
    assert disabled == [True, False] and columns == 5  # a double click does not add it twice
