# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "geometry-filter.js")

PAGE = """
const requests = [];
let reply = { status: 200, data: { image_count: 4 } };
globalThis.fetch = async (url) => {
  requests.push(String(url));
  return { ok: reply.status === 200, status: reply.status, json: async () => reply.data, headers: new Headers() };
};
const calls = [];
const makeState = (over = {}) => {
  const upper = document.createElement("div");
  upper.className = "review-end";
  const element = document.createElement("div");
  element.append(upper);
  return {
    base: "/api/projects/p1/detection", filter: null, classIds: [], signal: new AbortController().signal,
    reviewFilter: { element, set: (v) => calls.push(["review.set", v]) },
    filters: { set: (v) => calls.push(["filters.set", v]) },
    queue: { reload: (v) => calls.push(["queue.reload", v]) },
    check: { screen: {
      chooseReview: (_s, v) => calls.push(["chooseReview", v]),
      refreshSummary: () => calls.push(["refreshSummary"]),
    } },
    upper,
    ...over,
  };
};
"""


@needs_node
def test_isIssues_is_true_only_for_the_issues_filter():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        return [mod.isIssues({ filter: { kind: "issues" } }), mod.isIssues({ filter: { kind: "class" } }),
          mod.isIssues({ filter: null }), mod.isIssues({})];
        """,
    )
    assert shown == [True, False, False, False]


@needs_node
def test_the_chip_is_added_to_the_end_of_the_filter_and_shows_the_count_once_read():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = makeState();
        mod.buildIssuesFilter(s);
        const before = [s.issuesFilter.text.textContent, s.issuesFilter.button.hidden];
        await tick(); await tick();
        const button = s.upper.querySelector("button");
        return { before, after: s.issuesFilter.text.textContent, url: requests[0], shown: !button.hidden,
          pressed: button.getAttribute("aria-pressed"), inRow: button !== null };
        """,
    )
    # hidden until the count is read, so a screen with no problem never shows it for a moment
    assert shown["before"] == ["ui.checks.filter", True] and shown["after"] == "ui.flags.filter_count"
    assert shown["shown"] is True
    assert shown["url"] == "/api/projects/p1/detection/geometry-issues?limit=0"  # the count alone
    assert shown["pressed"] == "false" and shown["inRow"] is True


@needs_node
def test_the_chip_hides_with_no_problem_and_stays_while_the_issues_filter_is_on():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply = { status: 200, data: { image_count: 0 } };
        const s = makeState();
        mod.buildIssuesFilter(s);
        await tick(); await tick();
        const none = s.issuesFilter.button.hidden;
        s.filter = { kind: "issues" };
        mod.paintIssuesFilter(s);
        const on = s.issuesFilter.button.hidden;
        s.filter = null;
        s.issuesFilter.count = 2;
        mod.paintIssuesFilter(s);
        return [none, on, s.issuesFilter.button.hidden];
        """,
    )
    assert shown == [True, False, False]


@needs_node
def test_a_failed_count_read_keeps_the_chip_without_a_number():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply = { status: 500, data: { code: "boom" } };
        const s = makeState();
        mod.buildIssuesFilter(s);
        await tick(); await tick();
        const first = { text: s.issuesFilter.text.textContent, count: s.issuesFilter.count, hidden: s.issuesFilter.button.hidden };
        s.issuesFilter.count = 3;  // a later read that fails keeps the count drawn before
        mod.countLater(s);
        await new Promise((done) => setTimeout(done, 900)); await tick(); await tick();
        return { first, later: s.issuesFilter.count };
        """,
    )
    assert shown == {"first": {"text": "ui.checks.filter", "count": None, "hidden": False}, "later": 3}


@needs_node
def test_pressing_the_chip_filters_the_queue_to_issues_and_pressing_again_goes_back_to_the_list_and_image_it_left():
    # pressed again, it goes back to the image that was open before, not the one of the Issues list
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = makeState({ filter: { kind: "review", classIds: ["a"], level: "likely" }, includeHeld: false,
          order: "uncertain" });
        let index = 3;
        let current = { id: "img9" };
        s.queue = { reload: (...v) => calls.push(["queue.reload", ...v]), index: () => index,
          current: () => current };
        mod.buildIssuesFilter(s);
        await tick(); await tick();
        const button = s.upper.querySelector("button");
        button.click();
        const on = { filter: s.filter, pressed: button.getAttribute("aria-pressed") };
        index = 0;
        current = { id: "img2" };  // an image of the Issues list is on screen
        calls.length = 0;
        button.click();
        return { on, off: { filter: s.filter, pressed: button.getAttribute("aria-pressed") }, calls };
        """,
    )
    assert shown["on"] == {"filter": {"kind": "issues", "classIds": ["a"]}, "pressed": "true"}
    back = {"kind": "review", "classIds": ["a"], "level": "likely"}
    assert shown["off"] == {"filter": back, "pressed": "false"}
    assert shown["calls"] == [
        [
            "review.set",
            {
                "segment": "review",
                "level": "likely",
                "status": None,
                "includeReference": False,
                "order": "uncertain",
            },
        ],
        ["filters.set", back],
        ["queue.reload", back, {"id": "img9", "index": 3}],
        ["refreshSummary"],
    ]


@needs_node
def test_a_change_reads_the_count_again_once_after_a_short_delay():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = makeState();
        mod.buildIssuesFilter(s);
        await tick(); await tick();
        const clock = fakeClock();
        reply = { status: 200, data: { image_count: 1 } };
        mod.countLater(s); mod.countLater(s);
        const immediate = requests.length;
        await clock.advance(1000);
        return { immediate, total: requests.length, count: s.issuesFilter.count };
        """,
    )
    assert shown == {"immediate": 1, "total": 2, "count": 1}


@needs_node
def test_painting_and_reading_do_nothing_when_the_chip_was_never_built():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = makeState();
        mod.paintIssuesFilter(s);
        mod.countLater(s);
        return { built: s.issuesFilter ?? null, requests: requests.length };
        """,
    )
    assert shown == {"built": None, "requests": 0}


@needs_node
def test_the_count_asks_for_the_task_and_job_on_screen():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = makeState();
        s.scope = { task: 2, job: 3 };
        mod.buildIssuesFilter(s);
        await tick(); await tick();
        return requests[0];
        """,
    )
    assert shown == "/api/projects/p1/detection/geometry-issues?task=2&job=3&limit=0"
