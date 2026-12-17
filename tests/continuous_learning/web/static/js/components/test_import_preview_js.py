# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "import-preview.js")
API_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "api.js").as_uri())


SETUP = """
const makeState = (over = {}) => ({
  project: { id: "p1" }, state: { stripPrefix: false }, serial: 0, current: null,
  failure: document.createElement("p"), prefix: document.createElement("p"), ...over,
});
"""


@needs_node
def test_a_preview_read_is_stored_and_handed_to_the_callback():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = makeState();
        const seen = [];
        await mod.reloadPreview(s, async (id, state) => ({ id, strip: state.stripPrefix }), (x) => seen.push(x.current));
        return { current: s.current, seen, failure: s.failure.textContent, serial: s.serial };
        """,
    )
    assert shown == {
        "current": {"id": "p1", "strip": False},
        "seen": [{"id": "p1", "strip": False}],
        "failure": "",
        "serial": 1,
    }


@needs_node
def test_an_answer_that_arrives_after_a_newer_request_is_dropped():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = makeState();
        const waits = [];
        const request = () => new Promise((resolve) => waits.push(resolve));
        const seen = [];
        const first = mod.reloadPreview(s, request, () => seen.push("first"));
        const second = mod.reloadPreview(s, request, () => seen.push("second"));
        s.current = null;
        waits[1]({ name: "new" });
        await second;
        waits[0]({ name: "old" });
        await first;
        return { seen, current: s.current };
        """,
    )
    assert shown == {"seen": ["second"], "current": {"name": "new"}}


@needs_node
def test_a_refusal_of_the_server_is_written_in_the_failure_line_and_other_errors_are_thrown():
    shown = dom_run(
        MODULE,
        SETUP
        + f"""
        const {{ ApiError }} = await import({API_URL});
        const s = makeState();
        s.failure.textContent = "old";
        await mod.reloadPreview(s, async () => {{ throw new ApiError(400, "folder_not_found", {{}}, "No such folder"); }}, () => {{}});
        const written = s.failure.textContent;
        let thrown = null;
        try {{
          await mod.reloadPreview(s, async () => {{ throw new TypeError("bug"); }}, () => {{}});
        }} catch (error) {{ thrown = error.message; }}
        return {{ written, thrown }};
        """,
    )
    assert shown == {"written": "No such folder", "thrown": "bug"}


@needs_node
def test_the_prefix_note_is_hidden_without_a_prefix_and_its_button_toggles_the_strip():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = makeState({ current: { prefix: null } });
        const reloads = [];
        mod.paintPrefix(s, (x) => reloads.push(x.state.stripPrefix));
        const hidden = s.prefix.hidden;
        s.current = { prefix: "IMG_" };
        mod.paintPrefix(s, (x) => reloads.push(x.state.stripPrefix));
        const found = s.prefix.querySelector("span").textContent;
        const label = s.prefix.querySelector("button").textContent;
        s.prefix.querySelector("button").click();
        mod.paintPrefix(s, () => {});
        return { hidden, found, label, reloads, applied: s.prefix.querySelector("span").textContent,
          keep: s.prefix.querySelector("button").textContent, shownAgain: s.prefix.hidden };
        """,
    )
    assert shown == {
        "hidden": True,
        "found": "ui.labeled.prefix.found",
        "label": "ui.labeled.prefix.strip",
        "reloads": [True],
        "applied": "ui.labeled.prefix.applied",
        "keep": "ui.labeled.prefix.keep",
        "shownAgain": False,
    }


@needs_node
def test_the_new_classes_text_lists_up_to_six_names_and_is_empty_for_none():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        return [mod.newClassesText([]), mod.newClassesText(["a", "b"]),
          mod.newClassesText(["a", "b", "c", "d", "e", "f", "g"])];
        """,
    )
    assert shown[0] == "" and shown[1] == " ui.labeled.summary_new" and shown[2] == " ui.labeled.summary_new"
