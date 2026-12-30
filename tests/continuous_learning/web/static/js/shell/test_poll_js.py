from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "poll.js")

PAGE = """
const delays = [];
const realTimeout = globalThis.setTimeout;
globalThis.setTimeout = (fn, ms) => { delays.push(ms); return realTimeout(fn, 0); };
const urls = [];
let answers = [];
globalThis.fetch = async (url) => {
  urls.push(String(url));
  const { status = 200, body = {} } = answers.shift() ?? { status: 500 };
  return { ok: status < 300, status, json: async () => body, headers: new Headers() };
};
const job = (state, extra = {}) => ({ body: { id: "j1", state, ...extra } });
"""


@needs_node
def test_a_job_is_followed_until_it_ends_and_every_answer_reaches_the_caller():
    seen = dom_run(
        MODULE,
        PAGE
        + """
answers = [job("queued"), job("running", { progress: 0.5 }), job("done")];
const updates = [];
const result = await mod.pollJob("j1", (item) => updates.push(item.state), new AbortController().signal);
return { result: result.state, updates, urls, delays };
""",
    )
    assert seen["result"] == "done"
    assert seen["updates"] == ["queued", "running", "done"]
    assert seen["urls"] == ["/api/jobs/j1"] * 3
    assert seen["delays"] == [500, 500]


@needs_node
def test_two_listeners_of_a_job_share_one_poller_and_a_late_one_is_told_the_last_answer():
    seen = dom_run(
        MODULE,
        PAGE
        + """
answers = [job("queued"), job("running"), job("done")];
const early = [];
const late = [];
const first = mod.pollJob("j1", (item) => early.push(item.state), new AbortController().signal);
await Promise.resolve();
const second = mod.pollJob("j1", (item) => late.push(item.state), new AbortController().signal);
const [one, two] = await Promise.all([first, second]);
return { one: one.state, two: two.state, early, late, calls: urls.length };
""",
    )
    assert seen["one"] == seen["two"] == "done" and seen["calls"] == 3
    assert seen["early"] == ["queued", "running", "done"] and seen["late"][-2:] == ["running", "done"]


@needs_node
def test_the_poller_stops_when_the_last_listener_leaves_and_slows_down_on_a_long_job():
    seen = dom_run(
        MODULE,
        PAGE
        + """
answers = Array.from({ length: 40 }, () => job("running")).concat([job("done")]);
await mod.pollJob("j1", () => {}, new AbortController().signal);
const gone = new AbortController();
const left = mod.pollJob("j2", () => {}, gone.signal);
gone.abort();
return { pace: [...new Set(delays)], left: await left, steady: delays.slice(-1)[0] };
""",
    )
    assert seen["pace"] == [500, 1000, 2000] and seen["steady"] == 2000 and seen["left"] is None


@needs_node
def test_every_finished_state_ends_the_loop():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const states = {};
for (const state of ["done", "failed", "cancelled"]) {
  answers = [job(state)];
  states[state] = (await mod.pollJob("j1", () => {}, new AbortController().signal)).state;
}
return { states, listed: mod.FINISHED_STATES };
""",
    )
    assert seen["states"] == {"done": "done", "failed": "failed", "cancelled": "cancelled"}
    assert seen["listed"] == ["done", "failed", "cancelled"]


@needs_node
def test_a_failed_request_is_retried_more_slowly_and_the_pace_recovers_after_an_answer():
    seen = dom_run(
        MODULE,
        PAGE
        + """
answers = [{ status: 503, body: { code: "busy" } }, job("running"), job("running"), job("done")];
const updates = [];
await mod.pollJob("j1", (item) => updates.push(item.state), new AbortController().signal);
return { delays, updates, calls: urls.length };
""",
    )
    assert seen["delays"] == [2000, 500, 500]
    assert seen["updates"] == ["running", "running", "done"]
    assert seen["calls"] == 4


@needs_node
def test_a_job_that_does_not_exist_ends_the_loop_with_the_error():
    seen = dom_run(
        MODULE,
        PAGE
        + """
answers = [{ status: 404, body: { code: "job_not_found", params: {}, detail: "no job" } }];
try {
  await mod.pollJob("gone", () => {}, new AbortController().signal);
} catch (error) {
  return { name: error.constructor.name, status: error.status, code: error.code };
}
return null;
""",
    )
    assert seen == {"name": "ApiError", "status": 404, "code": "job_not_found"}


@needs_node
def test_an_aborted_signal_stops_the_loop_with_null_and_without_a_request():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const before = new AbortController();
before.abort();
const first = await mod.pollJob("j1", () => {}, before.signal);
const during = new AbortController();
answers = [job("running"), job("running"), job("done")];
const second = await mod.pollJob("j1", () => during.abort(), during.signal);
return { first, second, calls: urls.length };
""",
    )
    assert seen == {"first": None, "second": None, "calls": 1}


@needs_node
def test_pause_ends_at_once_when_the_signal_aborts():
    seen = dom_run(
        MODULE,
        PAGE
        + """
globalThis.setTimeout = () => 0;
const control = new AbortController();
let done = false;
const waiting = mod.pause(1e9, control.signal).then(() => { done = true; });
await Promise.resolve();
const early = done;
control.abort();
await waiting;
return { early, done };
""",
    )
    assert seen == {"early": False, "done": True}


@needs_node
def test_the_active_job_is_the_first_unfinished_one_that_matches():
    seen = dom_run(
        MODULE,
        PAGE
        + """
answers = [{ body: { jobs: [
  { id: "b", state: "running", kind: "train" }, { id: "c", state: "queued", kind: "import" },
  { id: "d", state: "running", kind: "import" },
] } }, { body: { jobs: [{ id: "a", state: "done", kind: "import" }] } }];
const found = await mod.findActiveJob("p 1/x", (item) => item.kind === "import");
answers = [{ body: { jobs: [] } }, { body: { jobs: [{ id: "a", state: "failed", kind: "import" }] } }];
const none = await mod.findActiveJob("p1", () => true);
return { found: found.id, none, url: urls[0] };
""",
    )
    assert seen["found"] == "c"
    assert seen["none"] is None
    assert seen["url"] == "/api/jobs?project=p%201%2Fx&state=queued&state=running"


@needs_node
def test_the_paused_job_is_the_newest_ended_one_that_matches_when_it_can_go_on():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const learn = (id, state, extra = {}) => ({ id, state, kind: "learn", ...extra });
let project = 0;
const ask = async (ended) => {
  project += 1;
  answers = [{ body: { jobs: [{ id: "r", state: "running", kind: "import" }] } }, { body: { jobs: ended } }];
  return (await mod.findPausedJob(`p${project}`, (item) => item.kind === "learn"))?.id ?? null;
};
const other = { id: "i", state: "done", kind: "import" };
const paused = await ask([other, learn("b", "cancelled", { resumable: true }), learn("a", "done")]);
const later = await ask([learn("c", "done"), learn("b", "cancelled", { resumable: true })]);
const lost = await ask([learn("b", "cancelled", { resumable: false })]);
const interrupted = await ask([learn("d", "failed", { error_code: "interrupted", resumable: true })]);
answers = [{ status: 500, body: { code: "boom" } }];
const unread = await mod.findPausedJob("unread", () => true);
return { paused, later, lost, interrupted, unread };
""",
    )
    assert seen == {"paused": "b", "later": None, "lost": None, "interrupted": "d", "unread": None}


@needs_node
def test_an_unreadable_list_of_jobs_means_there_is_nothing_to_reattach():
    seen = dom_run(
        MODULE,
        PAGE
        + """
answers = [{ status: 500, body: { code: "boom" } }];
return await mod.findActiveJob("p1", () => true);
""",
    )
    assert seen is None


@needs_node
def test_cancelling_posts_to_the_job_and_a_job_that_already_ended_is_not_an_error():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const posts = [];
const realFetch = globalThis.fetch;
globalThis.fetch = async (url, init = {}) => {
  posts.push([String(url), init.method]);
  return realFetch(url, init);
};
const finished = { status: 409, body: { code: "job_finished" } };
answers = [job("running", { cancel_requested: true }), finished, { status: 500 }];
const asked = await mod.cancelJob("j 1");
const ended = await mod.cancelJob("j 1");
const refused = await mod.cancelJob("j 1").then(() => "returned", (error) => error.status);
return { posts, refused, asked, ended };
""",
    )
    assert seen["posts"] == [["/api/jobs/j%201/cancel", "POST"]] * 3
    assert seen["refused"] == 500
    assert seen["asked"]["cancel_requested"] is True
    assert seen["ended"] is None


@needs_node
def test_cancelling_the_followed_job_turns_the_button_off_and_ignores_a_failed_request():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const posts = [];
const realFetch = globalThis.fetch;
globalThis.fetch = async (url, init = {}) => {
  posts.push(String(url));
  return realFetch(url, init);
};
const section = { jobId: null, cancel: { disabled: false } };
await mod.cancelFollowedJob(section);
const idle = [posts.length, section.cancel.disabled];
section.jobId = "j1";
answers = [{ status: 500 }];
await mod.cancelFollowedJob(section);
return { idle, posts, disabled: section.cancel.disabled };
""",
    )
    assert seen["idle"] == [0, False]
    assert seen["posts"] == ["/api/jobs/j1/cancel"] and seen["disabled"] is True


@needs_node
def test_the_signal_helper_of_the_js_tests_gives_a_real_signal_that_is_not_aborted():
    found = dom_run(
        MODULE,
        "const signal = liveSignal(); let heard = false;"
        " signal.addEventListener('abort', () => { heard = true; });"
        " return [signal.aborted, signal instanceof AbortSignal, heard];",
    )
    assert found == [False, True, False]


@needs_node
def test_a_report_runs_once_for_a_job_until_it_ends_and_can_run_again_after():
    seen = dom_run(
        MODULE,
        """
const runs = [];
let finish;
const report = () => { runs.push("run"); return new Promise((done) => { finish = done; }); };
const first = mod.reportOnce("j1", report);
const second = await mod.reportOnce("j1", report);
const other = mod.reportOnce("j2", () => Promise.resolve("other"));
finish("first");
const results = [await first, second, await other];
const again = mod.reportOnce("j1", report);
finish("again");
await again;
return { runs: runs.length, results };
""",
    )
    assert seen == {"runs": 2, "results": ["first", None, "other"]}


@needs_node
def test_reads_of_the_jobs_of_a_project_share_one_request_while_waiting_and_for_a_moment_after():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const pending = [];
globalThis.setTimeout = (fn, ms, ...args) => { pending.push({ fn, ms, args }); return pending.length; };
answers = [
  { body: { jobs: [{ id: "a" }] } }, { body: { jobs: [{ id: "x" }] } },
  { body: { jobs: [] } }, { body: { jobs: [{ id: "y" }] } },
];
const [first, second] = await Promise.all([mod.projectJobs("p1"), mod.projectJobs("p1")]);
const justAfter = await mod.projectJobs("p1");
const requestsOnLoad = urls.length;
for (const timer of pending.splice(0)) { timer.fn(...timer.args); }
const later = await mod.projectJobs("p1");
return {
  first: first.map((job) => job.id), second: second[0].id, justAfter: justAfter[0].id,
  requestsOnLoad, later: later[0].id, urls,
};
""",
    )
    live = "/api/jobs?project=p1&state=queued&state=running"
    ended = "/api/jobs?project=p1&state=done&state=failed&state=cancelled&limit=50"
    assert seen["first"] == ["a", "x"] and seen["second"] == seen["justAfter"] == "a"
    assert seen["requestsOnLoad"] == 2 and seen["later"] == "y" and seen["urls"] == [live, ended] * 2


@needs_node
def test_a_fresh_read_of_the_jobs_asks_again_even_right_after_an_answer():
    seen = dom_run(
        MODULE,
        PAGE
        + """
globalThis.setTimeout = () => 0;
answers = [
  { body: { jobs: [{ id: "a" }] } }, { body: { jobs: [] } },
  { body: { jobs: [{ id: "b" }] } }, { body: { jobs: [] } },
];
const first = await mod.projectJobs("p1");
const again = await mod.projectJobs("p1", true);
const shared = await mod.projectJobs("p1");
return { first: first[0].id, again: again[0].id, shared: shared[0].id, calls: urls.length };
""",
    )
    assert seen == {"first": "a", "again": "b", "shared": "b", "calls": 4}


@needs_node
def test_a_failed_read_of_the_jobs_is_not_kept_for_the_next_reader():
    seen = dom_run(
        MODULE,
        PAGE
        + """
answers = [{ status: 500 }, { status: 500 }, { body: { jobs: [{ id: "a" }] } }, { body: { jobs: [] } }];
const failed = await mod.projectJobs("p1").then(() => false, () => true);
const retried = await mod.projectJobs("p1");
return { failed, retried: retried.map((job) => job.id), calls: urls.length };
""",
    )
    assert seen == {"failed": True, "retried": ["a"], "calls": 4}


@needs_node
def test_the_active_job_is_found_in_the_list_the_page_already_asked_for():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const listed = Promise.resolve([{ id: "a", state: "running", kind: "learn" }]);
const found = await mod.findActiveJob("p1", () => true, listed);
return { found: found.id, urls };
""",
    )
    assert seen == {"found": "a", "urls": []}
