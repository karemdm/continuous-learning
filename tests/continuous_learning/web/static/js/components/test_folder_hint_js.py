# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "folder-hint.js")

PAGE = """
const requests = [];
let listing = { status: 200, data: { entries: [] } };
globalThis.fetch = async (url) => {
  requests.push(String(url));
  return { ok: listing.status === 200, status: listing.status, json: async () => listing.data, headers: new Headers() };
};
const names = (count) => ({ entries: Array.from({ length: count }, (_, i) => ({ name: `c${i}` })) });
const make = (value, onLabeled = () => {}) => {
  const input = document.createElement("input");
  input.value = value;
  const hint = mod.createFolderHint({ input, onLabeled });
  return { input, hint };
};
const change = async (input, value) => {
  input.value = value;
  input.dispatchEvent(new Event("change"));
  await tick(); await tick();
};
"""


@needs_node
def test_a_folder_with_two_or_more_subfolders_shows_the_hint_with_the_count():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        listing = { status: 200, data: names(3) };
        const { hint } = make("/data/classes");
        await tick(); await tick();
        return { hidden: hint.element.hidden, url: requests[0], id: hint.element.id };
        """,
    )
    assert shown == {
        "hidden": False,
        "url": "/api/browse?path=%2Fdata%2Fclasses",
        "id": "folder-labeled-hint",
    }


@needs_node
def test_one_subfolder_or_an_empty_field_keeps_the_hint_hidden():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        listing = { status: 200, data: names(1) };
        const { input, hint } = make("/one");
        await tick(); await tick();
        const one = hint.element.hidden;
        await change(input, "   ");
        return { one, blank: hint.element.hidden, calls: requests.length };
        """,
    )
    assert shown == {"one": True, "blank": True, "calls": 1}


@needs_node
def test_a_path_the_server_refuses_shows_nothing_and_a_new_path_shows_it_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        listing = { status: 400, data: { code: "folder_not_found" } };
        const { input, hint } = make("/missing");
        await tick(); await tick();
        const refused = hint.element.hidden;
        listing = { status: 200, data: names(2) };
        await change(input, "/real");
        return { refused, after: hint.element.hidden };
        """,
    )
    assert shown == {"refused": True, "after": False}


@needs_node
def test_the_button_calls_the_labeled_import():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        let calls = 0;
        const { hint } = make("", () => { calls += 1; });
        hint.element.querySelector("button").click();
        return { calls, hiddenAtStart: hint.element.hidden };
        """,
    )
    assert shown == {"calls": 1, "hiddenAtStart": True}
