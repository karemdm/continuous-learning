from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-jobs.js")

PAGE = """
const urls = [];
const script = (states) => {
  let at = 0;
  globalThis.fetch = async (url) => {
    urls.push(String(url));
    const state = states[Math.min(at, states.length - 1)];
    at += 1;
    return { ok: true, status: 200, json: async () => ({ id: "j1", state }), headers: new Headers() };
  };
};
"""


@needs_node
def test_waiting_for_a_job_returns_it_as_soon_as_it_is_done():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        script(["done"]);
        const job = await mod.waitForJob("j1");
        return { job, urls };
        """,
    )
    assert shown["job"] == {"id": "j1", "state": "done"}
    assert shown["urls"] == ["/api/jobs/j1"]


@needs_node
def test_waiting_for_a_job_keeps_polling_while_it_runs():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        script(["queued", "running", "failed"]);
        const job = await mod.waitForJob("j7");
        return { state: job.state, polls: urls.length, first: urls[0] };
        """,
    )
    assert shown == {"state": "failed", "polls": 3, "first": "/api/jobs/j7"}


@needs_node
def test_a_cancelled_job_also_ends_the_wait():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        script(["running", "cancelled"]);
        const job = await mod.waitForJob("j2");
        return { state: job.state, polls: urls.length };
        """,
    )
    assert shown == {"state": "cancelled", "polls": 2}
