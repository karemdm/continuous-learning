# ruff: noqa: E501 (lines of JavaScript)
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_screen

MODULE = ("components", "label", "label-tools.js")


@needs_node
def test_the_tool_rail_lists_only_the_tools_of_each_type():
    # classification has one tool, detection Select, Box and Pan,
    # segmentation Select, Polygon, Brush, Eraser, Click-to-segment and Pan
    shown = dom_run(
        MODULE,
        """
        const rail = mod.createToolRail({ items: mod.TOOLS.detection });
        return { tools: Object.fromEntries(Object.entries(mod.TOOLS).map(([type, tools]) => [type, tools.map((tool) => tool.id)])),
          buttons: rail.element.querySelectorAll(".tool-button").map((button) => button.dataset.tool) };
        """,
    )
    assert shown["tools"] == {
        "classification": ["classify"],
        "detection": ["select", "box", "pan"],
        "segmentation": ["select", "polygon", "brush", "eraser", "segment", "pan"],
    }
    assert shown["buttons"] == ["select", "box", "pan"]


@needs_node
def test_a_disabled_tool_stays_on_the_rail_with_its_reason_and_its_key():
    shown = dom_run(
        MODULE,
        """
        const clicks = [];
        const rail = mod.createToolRail({ items: [{ id: "box", icon: "box", label: "ui.label.tool.box", caption: "ui.label.tool.box_short", keys: "B", onClick: () => clicks.push("box") }] });
        const button = rail.element.querySelector(".tool-button");
        rail.setPressed("box", true);
        rail.setDisabled("box", true, "Why");
        button.click();
        return [button.getAttribute("aria-pressed"), button.getAttribute("aria-disabled"), button.title, clicks, button.getAttribute("aria-keyshortcuts")];
        """,
    )
    assert shown == ["true", "true", "ui.label.tool.box. Why", ["box"], "B"]


@needs_node
def test_a_tool_with_nothing_to_show_can_leave_the_rail_and_come_back():
    shown = dom_run(
        MODULE,
        """
        const rail = mod.createToolRail({ items: [{ id: "region", icon: "segment", label: "ui.anomaly.region.label", caption: "ui.anomaly.region.caption" }] });
        const button = rail.element.querySelector(".tool-button");
        rail.setHidden("region", true);
        const gone = button.hidden;
        rail.setHidden("region", false);
        return [gone, button.hidden];
        """,
    )
    assert shown == [True, False]


@needs_node
def test_a_note_follows_the_name_of_a_pressed_tool_without_renaming_it():
    shown = dom_run(
        MODULE,
        """
        const rail = mod.createToolRail({ items: [{ id: "region", icon: "eye", label: "ui.anomaly.region.label", caption: "ui.anomaly.region.caption", pressed: true }] });
        const button = rail.element.querySelector(".tool-button");
        rail.setNote("region", "ui.anomaly.region.empty");
        const noted = [button.getAttribute("aria-label"), button.title, button.getAttribute("aria-pressed")];
        rail.setNote("region", "");
        return [noted, button.getAttribute("aria-label")];
        """,
    )
    assert shown == [
        [
            "ui.anomaly.region.label. ui.anomaly.region.empty",
            "ui.anomaly.region.label. ui.anomaly.region.empty",
            "true",
        ],
        "ui.anomaly.region.label",
    ]


def test_the_tabs_of_the_label_screen_list_only_panels_that_exist():
    # the tabs are wired inside the whole Label screen, which does not run in Node
    ids = re.findall(r'\{ id: "([a-z]+)", label: "ui\.label\.(?:classes|tab\.[a-z]+)"', read_label_screen())
    assert ids == ["classes", "info"]


@needs_node
def test_the_rail_leaves_out_a_tool_with_nothing_to_switch():
    shown = dom_run(
        MODULE,
        """
        return Object.fromEntries(["classification", "detection", "anomaly"].map((type) => [type, mod.railTools(type).map((tool) => tool.id)]));
        """,
    )
    assert shown == {"classification": [], "detection": ["select", "box", "pan"], "anomaly": []}
