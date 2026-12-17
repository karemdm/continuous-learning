from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "runs-feed.js")

SETUP = """
const state = { page: { runs: [], total: 0 }, fail: false, reads: 0 };
globalThis.fetch = async () => {
  state.reads += 1;
  return {
    status: state.fail ? 500 : 200,
    ok: !state.fail,
    headers: { get: () => null },
    json: async () => (state.fail ? { code: "boom" } : state.page),
  };
};
const feed = (signal = new AbortController().signal) => mod.createRunsFeed({ base: "/api/x", signal });
"""


@needs_node
def test_a_run_is_going_while_it_is_running_or_waiting_in_the_queue():
    code = (
        'return ["running", "queued", "done", "failed", "cancelled"].map((state) => mod.isGoing({ state }));'
    )
    assert dom_run(MODULE, code) == [True, True, False, False, False]


@needs_node
def test_a_reading_keeps_the_runs_and_the_total_and_tells_the_subscribers():
    code = (
        SETUP
        + """
        state.page = { runs: [{ state: "done", id: 1 }], total: 9 };
        const f = feed();
        const heard = [];
        const stop = f.subscribe((runs) => heard.push(runs.length));
        await f.refresh();
        stop();
        await f.refresh();
        return { runs: f.runs().length, total: f.total(), heard, error: f.error() };
        """
    )
    assert dom_run(MODULE, code) == {"runs": 1, "total": 9, "heard": [1], "error": None}


@needs_node
def test_the_total_falls_back_to_the_runs_read_and_a_failed_reading_keeps_the_last_list():
    code = (
        SETUP
        + """
        state.page = { runs: [{ state: "done" }, { state: "done" }] };
        const f = feed();
        await f.refresh();
        const total = f.total();
        state.fail = true;
        await f.refresh();
        return { total, kept: f.runs().length, failed: f.error() !== null };
        """
    )
    assert dom_run(MODULE, code) == {"total": 2, "kept": 2, "failed": True}


@needs_node
def test_nothing_polls_when_no_run_is_going_after_a_refresh():
    code = (
        SETUP
        + """
        state.page = { runs: [{ state: "done" }], total: 1 };
        const f = feed();
        await f.refresh();
        await tick();
        return state.reads;
        """
    )
    assert dom_run(MODULE, code) == 1


@needs_node
def test_a_watch_polls_again_until_it_is_released_and_the_signal_stops_it():
    code = (
        SETUP
        + """
        state.page = { runs: [{ state: "done" }], total: 1 };
        const control = new AbortController();
        const f = feed(control.signal);
        const release = f.watch();
        await tick();
        const first = state.reads;
        release();
        control.abort();
        await tick();
        await tick();
        return [first, state.reads];
        """
    )
    first, reads = dom_run(MODULE, code)
    assert first == 1 and reads == 1
