# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "path-line.js")

SETUP = """
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const copied = [];
Object.defineProperty(globalThis, "navigator", { configurable: true, value: { clipboard: { writeText: async (text) => { copied.push(text); } } } });
const LONG = "C:\\\\Users\\\\someone\\\\AppData\\\\Local\\\\Temp\\\\a-very-long-folder-name\\\\exports\\\\mask-png-per-class";
"""


@needs_node
def test_a_path_line_writes_the_whole_path_and_copies_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const line = mod.pathLine(LONG, "Folder:");
        line.querySelector("button").click();
        await tick();
        return { text: line.querySelector(".path-text").textContent, label: line.textContent.startsWith("Folder: "), copied, toast: region.children.length };
        """,
    )
    assert shown["text"].endswith("mask-png-per-class") and shown["text"].startswith("C:")
    assert shown["label"] is True
    assert len(shown["copied"]) == 1 and shown["copied"][0] == shown["text"]
    assert shown["toast"] == 1  # "Path copied."


@needs_node
def test_a_toast_with_a_path_stays_until_closed_and_offers_copy_path():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.showPathToast("Exported to the folder", LONG);
        const toast = region.children[0];
        const copy = [...toast.querySelectorAll("button")].find((b) => b.textContent === "ui.export.card.copy");
        copy.click();
        await tick();
        return { copied, hasCopy: Boolean(copy) };
        """,
    )
    assert shown["hasCopy"] is True and len(shown["copied"]) == 1
