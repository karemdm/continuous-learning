# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "measure-again.js")

PAGE = """
const requests = [];
let jobs = [{ id: "j1", state: "done", result: {} }];
let failStart = false;
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  requests.push({ path, method: init.method ?? "GET" });
  const answer = (status, data) => ({ ok: status < 400, status, json: async () => data, headers: new Headers() });
  if (path.endsWith("/measure")) {
    return failStart ? answer(409, { code: "busy", detail: "Project is busy" }) : answer(200, { id: "j1" });
  }
  if (path.startsWith("/api/jobs/j1")) {
    return answer(200, jobs[Math.min(requests.filter((r) => r.path === path).length - 1, jobs.length - 1)]);
  }
  return answer(200, {});
};
const host = document.createElement("div");
const run = (signal = new AbortController().signal) => mod.measureAgain({ base: "/api/projects/p1/detection", number: 3, host, signal });
"""


@needs_node
def test_a_finished_measure_empties_the_card_and_says_it_was_made():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const made = await run();
        return { made, children: host.children.length, paths: requests.map((r) => `${r.method} ${r.path}`) };
        """,
    )
    assert shown == {
        "made": True,
        "children": 0,
        "paths": ["POST /api/projects/p1/detection/models/3/measure", "GET /api/jobs/j1"],
    }


@needs_node
def test_a_failed_measure_says_so_and_offers_try_again_which_starts_it_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        jobs = [{ id: "j1", state: "failed" }];
        const made = await run();
        const card = { text: host.querySelector("p").textContent, buttons: host.querySelectorAll("button").map((b) => b.textContent) };
        jobs = [{ id: "j1", state: "done", result: {} }];
        host.querySelector("button").click();
        await tick(); await tick(); await tick();
        return { made, card, starts: requests.filter((r) => r.path.endsWith("/measure")).length, after: host.children.length };
        """,
    )
    assert shown["made"] is False
    assert shown["card"] == {"text": "ui.evaluate.box.measure_failed", "buttons": ["ui.retry"]}
    assert shown["starts"] == 2 and shown["after"] == 0


@needs_node
def test_a_cancelled_job_or_a_job_that_ended_with_cancelled_result_is_reported_as_cancelled():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        jobs = [{ id: "j1", state: "cancelled" }];
        const first = await run();
        const text = host.querySelector("p").textContent;
        jobs = [{ id: "j1", state: "done", result: { cancelled: true } }];
        const second = await run();
        return { first, second, text, again: host.querySelector("p").textContent };
        """,
    )
    assert shown == {
        "first": False,
        "second": False,
        "text": "ui.evaluate.box.measure_cancelled",
        "again": "ui.evaluate.box.measure_cancelled",
    }


@needs_node
def test_a_request_the_server_refuses_shows_its_reason_with_try_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        failStart = true;
        const made = await run();
        return { made, text: host.querySelector("p").textContent, buttons: host.querySelectorAll("button").length };
        """,
    )
    assert shown == {"made": False, "text": "Project is busy", "buttons": 1}


@needs_node
def test_while_the_job_runs_cancel_asks_the_server_and_leaving_the_page_stops_following():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        jobs = [{ id: "j1", state: "running" }];
        const controller = new AbortController();
        const pending = run(controller.signal);
        await tick(); await tick(); await tick();
        const cancel = host.querySelector("button");
        const label = cancel.textContent;
        jobs = [{ id: "j1", state: "running", cancel_requested: true }];  // what the server says once asked
        cancel.click();
        await tick(); await tick();
        const after = { disabled: cancel.disabled, text: cancel.textContent };
        controller.abort();
        const made = await pending;
        return { label, after, made, cancelCall: requests.some((r) => r.method === "POST" && r.path === "/api/jobs/j1/cancel") };
        """,
    )
    assert shown["label"] == "ui.evaluate.box.measure_cancel"
    assert shown["after"] == {"disabled": True, "text": "ui.evaluate.box.measure_cancelling"}
    assert shown["made"] is False and shown["cancelCall"] is True
