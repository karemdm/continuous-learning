from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "api.js")

PAGE = """
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const calls = [];
const reply = (status, data, headers = {}) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => data,
  headers: new Headers(headers),
});
let next = reply(200, {});
globalThis.fetch = async (url, init) => {
  calls.push({ url, init });
  if (next instanceof Error) {
    throw next;
  }
  return next;
};
const caught = async (promise) => {
  try {
    await promise;
    return null;
  } catch (error) {
    return error;
  }
};
"""


@needs_node
def test_a_call_sends_the_language_and_a_json_body_and_returns_the_answer():
    seen = dom_run(
        MODULE,
        PAGE
        + """
next = reply(200, { id: "p1" });
const data = await mod.api("/api/projects", { method: "POST", body: { name: "x" } });
const init = calls[0].init;
return { data, url: calls[0].url, method: init.method, body: init.body, headers: init.headers };
""",
    )
    assert seen["data"] == {"id": "p1"}
    assert (seen["url"], seen["method"]) == ("/api/projects", "POST")
    assert seen["body"] == '{"name":"x"}'
    assert seen["headers"]["Accept-Language"] == "en"
    assert seen["headers"]["Content-Type"] == "application/json"
    assert seen["headers"]["X-Consent-Probe"] == "1"


@needs_node
def test_a_get_has_no_body_or_content_type_and_no_content_gives_null():
    seen = dom_run(
        MODULE,
        PAGE
        + """
next = reply(204, null);
const data = await mod.api("/api/x");
const init = calls[0].init;
return { data, method: init.method, body: init.body ?? null, type: init.headers["Content-Type"] ?? null };
""",
    )
    assert seen == {"data": None, "method": "GET", "body": None, "type": None}


@needs_node
def test_an_error_answer_throws_an_api_error_and_shows_its_detail_as_a_toast():
    seen = dom_run(
        MODULE,
        PAGE
        + """
next = reply(409, { code: "name_taken", params: { name: "a" }, detail: "Name taken" });
const error = await caught(mod.api("/api/projects"));
return {
  isApiError: error instanceof mod.ApiError, status: error.status, code: error.code,
  params: error.params, message: error.message, toast: toasts.textContent,
  kind: toasts.firstElementChild.className,
};
""",
    )
    assert seen["isApiError"] is True
    assert (seen["status"], seen["code"], seen["params"]) == (409, "name_taken", {"name": "a"})
    assert seen["message"] == "Name taken"
    assert "Name taken" in seen["toast"]
    assert "toast-error" in seen["kind"]


@needs_node
def test_a_quiet_call_throws_without_a_toast_and_a_missing_code_becomes_unknown():
    seen = dom_run(
        MODULE,
        PAGE
        + """
next = reply(500, {});
const error = await caught(mod.api("/api/x", { quiet: true }));
return { code: error.code, params: error.params, message: error.message, toast: toasts.textContent };
""",
    )
    assert seen == {"code": "unknown", "params": {"code": "500"}, "message": "unknown", "toast": ""}


@needs_node
def test_an_unreachable_server_is_status_zero_and_a_consent_question_is_a_409():
    seen = dom_run(
        MODULE,
        PAGE
        + """
next = new TypeError("fetch failed");
const down = await caught(mod.api("/api/x", { quiet: true }));
next = reply(200, { code: "consent_needed", params: {} }, { "X-Consent-Needed": "1" });
const consent = await caught(mod.api("/api/x", { quiet: true }));
return { down: [down.status, down.code], consent: [consent.status, consent.code] };
""",
    )
    assert seen == {"down": [0, "network"], "consent": [409, "consent_needed"]}


@needs_node
def test_helpers_report_only_api_errors_and_say_when_a_retry_is_pointless():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const gone = new mod.ApiError(404, "project_not_found", {}, "gone");
const busy = new mod.ApiError(409, "job_running", { reason: "import, ml_train" }, "busy");
mod.report(busy);
const reported = toasts.textContent;
let bug = null;
try { mod.report(new RangeError("bug")); } catch (error) { bug = error.name; }
const quiet = await mod.quietly(Promise.reject(new Error("x")));
return {
  retry: [mod.canRetry(gone), mod.canRetry(busy), mod.canRetry(undefined)],
  reported, bug, quiet: quiet ?? null,
  reason: mod.reasonText("import, ml_train"), code: mod.codeText("corrupted_image"),
  text: mod.errorText(busy),
  named: [mod.inLanguage({ pt: "Tamanho", en: "Size" }), mod.inLanguage("steps"), mod.inLanguage(null)],
};
""",
    )
    assert seen["retry"] == [False, True, True]
    assert "busy" in seen["reported"]
    assert seen["bug"] == "RangeError"
    assert seen["quiet"] is None
    assert seen["reason"] == "import, ml_train"
    assert seen["text"] == "busy"
    assert seen["named"] == ["Size", "steps", None]
    assert seen["code"] == "error.unknown"


@needs_node
def test_reads_of_one_address_at_the_same_time_make_one_request_with_a_copy_each():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        next = reply(200, { items: [1] });
        const [first, second] = await Promise.all([mod.api("/api/x"), mod.api("/api/x")]);
        first.items.push(2);
        await mod.api("/api/y");
        await mod.api("/api/x");
        await mod.api("/api/x", { method: "POST", body: {} });
        return [calls.map((call) => call.url), second.items, first === second];
        """,
    )
    assert shown == [["/api/x", "/api/y", "/api/x", "/api/x"], [1], False]


@needs_node
def test_a_project_read_is_kept_while_a_screen_loads_until_a_write_or_an_ended_job():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.beginLoad();
        const types = "/api/projects/p0001/types";
        next = reply(200, { types: ["a"] });
        const first = await mod.api(types);
        first.types.push("b");
        const again = await mod.api(types);
        await mod.api("/api/projects/p0001/types/classification/labels/summary?");
        await mod.api("/api/projects/p0001/types/classification/labels/summary");
        const kept = calls.length;
        await mod.api("/api/projects/p0001/classes", { method: "POST", body: {} });
        await mod.api(types);
        const afterWrite = calls.length;
        next = reply(200, { state: "done" });
        await mod.api("/api/jobs/j1");
        await mod.api("/api/jobs/j1");
        next = reply(200, { types: ["a"] });
        await mod.api(types);
        await mod.api(types);
        return [again.types, kept, afterWrite, calls.length];
        """,
    )
    assert shown == [["a"], 2, 4, 7]


@needs_node
def test_a_project_read_is_never_kept_when_no_screen_is_loading():
    calls = dom_run(
        MODULE,
        PAGE
        + """
        await mod.api("/api/projects/p0001/types");
        await mod.api("/api/projects/p0001/types");
        return calls.length;
        """,
    )
    assert calls == 2


@needs_node
def test_the_label_summary_is_kept_a_moment_after_it_arrives_until_something_changes():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const summary = "/api/projects/p0001/types/classification/labels/summary";
        const tasks = "/api/projects/p0001/tasks?type=classification";
        const counts = [];
        await mod.api(summary);
        await mod.api(summary);
        await mod.api(tasks);
        await mod.api(tasks);
        counts.push(calls.length);  // the tasks are kept only while a screen loads
        await mod.api("/api/projects/p0001/classes", { method: "POST", body: {} });
        await mod.api(summary);
        counts.push(calls.length);
        document.dispatchEvent(new CustomEvent("cl:queue"));
        await mod.api(summary);
        counts.push(calls.length);
        const now = Date.now;
        Date.now = () => now() + 2500;
        await mod.api(summary);
        Date.now = now;
        counts.push(calls.length);
        return counts;
        """,
    )
    assert shown == [3, 5, 6, 7]  # one summary read; then a write, a queue change and the time read again


@needs_node
def test_attempt_shows_a_refusal_of_the_api_in_a_toast_and_lets_other_errors_through():
    seen = dom_run(
        MODULE,
        PAGE
        + """
next = reply(409, { detail: "Taken", code: "conflict", params: {} });
const refused = await mod.attempt(() => mod.api("/api/x", { method: "POST", quiet: true }));
const toast = toasts.children.length;
const answered = await mod.attempt(async () => ({ ok: 1 }));
const other = await caught(mod.attempt(async () => { throw new TypeError("bug"); }));
return { refused, toast, answered, other: other?.name };
""",
    )
    assert seen == {"refused": None, "toast": 1, "answered": {"ok": 1}, "other": "TypeError"}


@needs_node
def test_a_mark_is_null_while_a_write_is_on_its_way_and_a_write_that_ends_after_it_counts():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const before = mod.writeMark();
        let release;
        const held = new Promise((resolve) => { release = resolve; });
        globalThis.fetch = async (url, init) => {
          calls.push({ url, init });
          await held;
          return reply(200, {});
        };
        const write = mod.api("/api/x", { method: "POST", body: {} });
        const during = mod.writeMark();
        const duringCounts = mod.wroteSince(before);
        release();
        await write;
        const after = mod.writeMark();
        return {
          before: typeof before, during, duringCounts,
          afterCounts: mod.wroteSince(before), after: typeof after, markAfterCounts: mod.wroteSince(after),
        };
        """,
    )
    assert shown == {
        "before": "number",
        "during": None,
        "duringCounts": True,
        "afterCounts": True,
        "after": "number",
        "markAfterCounts": False,
    }


@needs_node
def test_a_null_mark_always_counts_and_a_read_alone_is_not_a_write():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const mark = mod.writeMark();
        next = reply(200, { id: "x" });
        await mod.api("/api/x");
        return { nullCounts: mod.wroteSince(null), readAlone: mod.wroteSince(mark) };
        """,
    )
    assert shown == {"nullCounts": True, "readAlone": False}


@needs_node
def test_a_job_that_ended_counts_as_a_write_and_a_job_still_running_does_not():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const mark = mod.writeMark();
        next = reply(200, { state: "running" });
        await mod.api("/api/jobs/j1");
        const running = mod.wroteSince(mark);
        const ended = [];
        for (const state of ["done", "failed", "cancelled"]) {
          const since = mod.writeMark();
          next = reply(200, { state });
          await mod.api("/api/jobs/j1");
          ended.push(mod.wroteSince(since));
        }
        return { running, ended };
        """,
    )
    assert shown == {"running": False, "ended": [True, True, True]}


@needs_node
def test_the_load_of_a_screen_is_not_a_write():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const mark = mod.writeMark();
        mod.beginLoad();
        return mod.wroteSince(mark);
        """,
    )
    assert shown is False
