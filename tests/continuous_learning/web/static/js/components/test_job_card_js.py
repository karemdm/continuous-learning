# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "job-card.js")

SETUP = """
const cancelled = [];
const state = () => ({ name: "demo", job: null, element: document.createElement("section"), signature: "",
  liveBar: null, liveLine: null, liveTitle: null, onCancel: (id) => cancelled.push(id) });
const parts = {
  tone: (job) => (job.state === "failed" ? "danger" : "ok"),
  ended: (s, job) => [document.createElement("p")],
  running: (job) => ({ icon: "upload", title: job.cancel_requested ? "stopping" : "working", source: "from here",
    cancel: job.cancel_requested ? "stopping" : "Cancel", note: "it stops", progress: "demo.progress" }),
};
const running = (over = {}) => ({ id: "j1", state: "running", progress: { done: 1, total: 4 }, ...over });
const draw = (s, job) => { s.job = job; mod.paintJob(s, parts); };
"""


@needs_node
def test_a_running_job_shows_its_texts_a_bar_and_a_cancel_that_asks_for_that_job():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = state();
        draw(s, running());
        const q = (selector) => s.element.querySelector(selector);
        q("button").click();
        return { hidden: s.element.hidden, classes: s.element.className, title: q("h2").textContent,
          source: q(".import-source").textContent, note: q(".import-note").textContent, line: q(".import-line").textContent,
          bar: q("progress").value, labelled: q("progress").getAttribute("aria-labelledby") === q("h2").id,
          id: q("h2").id, cancelled };
        """,
    )
    assert shown == {
        "hidden": False,
        "classes": "import-card demo-card",
        "title": "working",
        "source": "from here",
        "note": "it stops",
        "line": "demo.progress",
        "bar": 25,
        "labelled": True,
        "id": "demo-card-title",
        "cancelled": ["j1"],
    }


@needs_node
def test_progress_moves_the_numbers_in_place_and_a_new_state_or_job_builds_the_view_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = state();
        draw(s, running());
        const button = s.element.querySelector("button");
        draw(s, running({ progress: { done: 3, total: 4 } }));
        const moved = { same: s.element.querySelector("button") === button, bar: s.element.querySelector("progress").value };
        draw(s, running({ progress: { done: 0, total: 0 } }));
        const unknown = s.element.querySelector("progress").hasAttribute("value");
        draw(s, running({ cancel_requested: true }));
        const asked = { title: s.element.querySelector("h2").textContent, disabled: s.element.querySelector("button").disabled };
        draw(s, running({ id: "j2" }));
        return { moved, unknown, asked, next: s.element.querySelector("button").disabled };
        """,
    )
    assert shown == {
        "moved": {"same": True, "bar": 75},
        "unknown": False,
        "asked": {"title": "stopping", "disabled": True},
        "next": False,
    }


@needs_node
def test_an_ended_job_takes_its_tone_and_content_and_no_job_empties_the_card():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = state();
        draw(s, running());
        draw(s, { id: "j1", state: "failed" });
        const failed = { classes: s.element.className, kids: s.element.children.length, bar: s.liveBar };
        draw(s, { id: "j1", state: "done" });
        const done = s.element.className;
        draw(s, null);
        return { failed, done, hidden: s.element.hidden, kids: s.element.children.length };
        """,
    )
    assert shown == {
        "failed": {"classes": "report report-compact report-danger demo-card", "kids": 1, "bar": None},
        "done": "report report-compact report-ok demo-card",
        "hidden": True,
        "kids": 0,
    }
