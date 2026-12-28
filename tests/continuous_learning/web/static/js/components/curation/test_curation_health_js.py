# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-health.js")

FETCH = """
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const asked = [];
const answer = (body) => ({ status: 200, ok: true, headers: { get: () => null }, json: async () => body });
const stub = (listed, polled) => {
  globalThis.fetch = async (url, options = {}) => {
    asked.push(`${options.method ?? "GET"} ${url}`);
    if (options.method === "POST") return answer({ id: "j1", state: "queued", kind: "curation_health" });
    if (String(url).startsWith("/api/jobs?")) return answer({ jobs: listed, total: listed.length });
    return answer(polled);
  };
};
const makeState = () => ({ project: { id: "p1" }, healthJob: null, healthRun: null, signal: new AbortController().signal });
"""


@needs_node
def test_the_progress_line_says_queued_waiting_or_how_many_images_are_done():
    shown = dom_run(
        MODULE,
        """
        return [
          mod.healthProgressText({ state: "queued", progress: null }),
          mod.healthProgressText({ state: "queued", ahead: 1, progress: null }),
          mod.healthProgressText({ state: "running", progress: { done: 3, total: 9 } }),
          mod.healthProgressText({ state: "running", progress: { done: 0, total: 0 } }),
        ];
        """,
    )
    assert shown == [
        "ui.curation.health_queued",
        "ui.curation.health_waiting",
        "ui.curation.health_progress",
        "ui.curation.health_running",
    ]


@needs_node
def test_a_run_is_shown_while_the_job_runs_and_reads_the_tab_when_it_ends():
    shown = dom_run(
        MODULE,
        FETCH
        + """
        stub([], { id: "j1", state: "done", kind: "curation_health", progress: { done: 2, total: 2 } });
        const s = makeState();
        const seen = [];
        let reloads = 0;
        await mod.runHealth(s, { paint: () => seen.push(Boolean(s.healthJob)), reload: async () => { reloads += 1; } });
        return { seen, reloads, after: s.healthJob, run: s.healthRun };
        """,
    )
    assert shown == {"seen": [True, False], "reloads": 1, "after": None, "run": None}


@needs_node
def test_a_job_that_already_runs_is_followed_again_after_a_reload():
    shown = dom_run(
        MODULE,
        FETCH
        + """
        const job = { id: "j1", state: "running", kind: "curation_health", progress: { done: 1, total: 4 } };
        stub([{ id: "j0", state: "running", kind: "ml_train" }, job], { ...job, state: "done" });
        const s = makeState();
        const seen = [];
        let reloads = 0;
        await mod.attachHealth(s, { paint: () => seen.push(s.healthJob?.id ?? null), reload: async () => { reloads += 1; } });
        return { seen, reloads };
        """,
    )
    assert shown == {"seen": ["j1", None], "reloads": 1}


@needs_node
def test_nothing_is_followed_when_no_health_job_runs_or_the_screen_is_left():
    shown = dom_run(
        MODULE,
        FETCH
        + """
        stub([{ id: "j0", state: "running", kind: "ml_train" }], {});
        const s = makeState();
        let reloads = 0;
        const hooks = { paint: () => {}, reload: async () => { reloads += 1; } };
        await mod.attachHealth(s, hooks);
        const controller = new AbortController();
        const left = { ...makeState(), signal: controller.signal };
        stub([], { id: "j1", state: "running", kind: "curation_health" });
        const run = mod.runHealth(left, hooks);
        await tick();
        controller.abort();
        await run;
        return { reloads, job: s.healthJob, left: left.healthJob };
        """,
    )
    assert shown == {"reloads": 0, "job": None, "left": None}


@needs_node
def test_images_never_measured_queue_the_check_once_and_quietly():
    shown = dom_run(
        MODULE,
        FETCH
        + """
        stub([], { id: "j1", state: "done", kind: "curation_health", progress: { done: 2, total: 2 } });
        const hooks = { paint: () => {}, reload: async () => {} };
        const measured = { ...makeState(), parts: { health: { measured: 2, total: 2 } } };
        const fresh = { ...makeState(), parts: { health: { measured: 0, total: 2 } } };
        const unread = { ...makeState(), parts: { health: null } };
        const skipped = [mod.measureNew(measured, hooks), mod.measureNew(unread, hooks)];
        await mod.measureNew(fresh, hooks);
        const again = mod.measureNew(fresh, hooks) === undefined;
        return { skipped, again, posts: asked.filter((line) => line.startsWith("POST")).length,
                 toasts: toasts.children.length };
        """,
    )
    assert shown == {"skipped": [None, None], "again": True, "posts": 1, "toasts": 0}
