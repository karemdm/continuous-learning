# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "label", "label-instructions.js")

MOUNT = """
const mount = (project) => {
  const button = document.createElement("button");
  mod.mountInstructions(button, project, new AbortController().signal);
  const dialogs = document.querySelectorAll("dialog");
  dialogs.forEach((dialog) => dialog.remove());
  return { button, opened: dialogs.length };
};
"""


@needs_node
def test_the_button_is_hidden_without_instructions():
    shown = dom_run(
        MODULE,
        MOUNT
        + """
        const none = mount({ id: "p1", name: "P" });
        const empty = mount({ id: "p1", name: "P", instructions: "" });
        return [none.button.hidden, none.opened, empty.button.hidden, localStorage.getItem("cl.instructions-seen.p1")];
        """,
    )
    assert shown == [True, 0, True, None]


@needs_node
def test_the_instructions_open_once_per_version_of_the_text():
    shown = dom_run(
        MODULE,
        MOUNT
        + """
        const project = { id: "p1", name: "P", instructions: "Draw tight boxes." };
        const first = mount(project);
        const again = mount(project);
        const changed = mount({ ...project, instructions: "Draw loose boxes." });
        again.button.click();  // the button always opens them
        const clicked = document.querySelector("dialog .label-instructions")?.textContent;
        return [first.button.hidden, first.opened, again.opened, changed.opened, clicked];
        """,
    )
    assert shown == [False, 1, 0, 1, "Draw tight boxes."]


def test_label_mounts_the_button_for_every_type():
    # the wiring of the whole Label page, which does not run in Node
    page = read_static("js", "pages", "label.js")
    mount = page.index('mountInstructions(root.querySelector("#label-instructions"), project, signal)')
    assert mount < page.index("return drawn ? mountBoxes")
    template = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="label-instructions"' in template
