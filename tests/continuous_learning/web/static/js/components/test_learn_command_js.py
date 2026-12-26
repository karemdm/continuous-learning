import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "learn-command.js")
HOTKEYS_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri())

PAGE = (
    "const hotkeys = await import("
    + HOTKEYS_URL
    + """);
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const setup = (disabled, why) => {
  const button = document.createElement("button");
  button.disabled = disabled;
  button.title = "Learn from your examples";
  const reason = document.createElement("p");
  reason.textContent = why;
  const calls = [];
  const controller = new AbortController();
  mod.registerLearnCommand(button, reason, () => calls.push("act"), controller.signal);
  const command = () => hotkeys.listCommands().find((item) => item.id === "page.learn");
  return { calls, controller, command };
};
const toasts = () => region.querySelectorAll(".toast-message").map((node) => node.textContent);
"""
)


@needs_node
def test_the_command_runs_what_the_button_does_when_the_button_is_on():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { calls, command } = setup(false, "");
        command().run();
        return { calls, toasts: toasts() };
        """,
    )
    assert shown == {"calls": ["act"], "toasts": []}


@needs_node
def test_the_command_says_why_the_button_is_off_instead_of_acting():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { calls, command } = setup(true, "Label some images first");
        command().run();
        return { calls, toasts: toasts() };
        """,
    )
    assert shown == {"calls": [], "toasts": ["Label some images first"]}


@needs_node
def test_an_off_button_without_a_reason_line_gives_the_help_of_its_tooltip():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { command } = setup(true, "");
        command().run();
        return toasts();
        """,
    )
    assert shown == ["Learn from your examples"]


@needs_node
def test_leaving_the_page_removes_the_command():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { controller, command } = setup(false, "");
        const before = command() !== undefined;
        controller.abort();
        return { before, after: command() ?? null };
        """,
    )
    assert shown == {"before": True, "after": None}
