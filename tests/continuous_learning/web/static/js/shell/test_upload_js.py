from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "upload.js")

PAGE = """
class FakeXhr {
  constructor() {
    FakeXhr.last = this;
    this.headers = {};
    this.handlers = {};
    this.progress = null;
    this.sent = null;
    this.aborted = false;
    this.status = 0;
    this.responseText = "";
    this.upload = { addEventListener: (type, fn) => { this.progress = fn; } };
  }
  open(method, url) { this.method = method; this.url = url; }
  setRequestHeader(name, value) { this.headers[name] = value; }
  addEventListener(type, fn) { this.handlers[type] = fn; }
  send(body) { this.sent = body; }
  abort() { this.aborted = true; this.handlers.abort(); }
  answer(status, text) { this.status = status; this.responseText = text; this.handlers.load(); }
}
globalThis.XMLHttpRequest = FakeXhr;
const file = (name) => new File(["data"], name);
const outcome = (promise) => promise.then((value) => ({ value }), (error) => ({ error }));
"""


@needs_node
def test_files_are_sent_as_a_multipart_post_with_the_language_headers():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const done = mod.postFiles("/api/projects/p1/images/upload", [file("a.png"), file("b.png")]);
const xhr = FakeXhr.last;
xhr.answer(202, '{"job": "j1"}');
const form = xhr.sent;
return {
  answer: await done, method: xhr.method, url: xhr.url, headers: xhr.headers,
  files: form.getAll("files").map((item) => item.name),
};
""",
    )
    assert seen["answer"] == {"job": "j1"}
    assert (seen["method"], seen["url"]) == ("POST", "/api/projects/p1/images/upload")
    assert seen["headers"] == {"Accept": "application/json", "Accept-Language": "en"}
    assert seen["files"] == ["a.png", "b.png"]


@needs_node
def test_relative_paths_and_fields_are_form_parts_and_empty_fields_are_left_out():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const done = mod.postFiles("/up", [file("a.png")], {
  paths: ["dir/a.png"],
  fields: { detect_masks: true, depth: 0, note: "", skipped: null, missing: undefined },
});
const form = FakeXhr.last.sent;
FakeXhr.last.answer(200, "{}");
await done;
return {
  paths: form.getAll("paths"), masks: form.getAll("detect_masks"), depth: form.getAll("depth"),
  note: form.getAll("note"), skipped: form.has("skipped"), missing: form.has("missing"),
};
""",
    )
    assert seen["paths"] == ["dir/a.png"]
    assert seen["masks"] == ["true"]
    assert seen["depth"] == ["0"]
    assert seen["note"] == [""]
    assert (seen["skipped"], seen["missing"]) == (False, False)


@needs_node
def test_progress_reports_the_bytes_sent_and_the_total():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const steps = [];
const onProgress = (sent, total) => steps.push([sent, total]);
const done = mod.postFiles("/up", [file("a.png")], { onProgress });
FakeXhr.last.progress({ loaded: 10, total: 40 });
FakeXhr.last.progress({ loaded: 40, total: 40 });
FakeXhr.last.answer(200, "{}");
await done;
const quiet = mod.postFiles("/up", [file("a.png")]);
FakeXhr.last.progress({ loaded: 1, total: 2 });
FakeXhr.last.answer(200, "{}");
await quiet;
return steps;
""",
    )
    assert seen == [[10, 40], [40, 40]]


@needs_node
def test_an_error_answer_becomes_the_same_api_error_as_a_call_to_the_api():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const done = outcome(mod.postFiles("/up", [file("a.png")]));
FakeXhr.last.answer(409, '{"code": "job_running", "params": {"reason": "import"}, "detail": "busy"}');
const { error } = await done;
const plain = outcome(mod.postFiles("/up", [file("a.png")]));
FakeXhr.last.answer(502, "<html>bad gateway</html>");
const html = (await plain).error;
return {
  named: error.constructor.name, status: error.status, code: error.code,
  params: error.params, message: error.message,
  html: [html.status, html.code, html.params],
};
""",
    )
    assert seen["named"] == "ApiError"
    assert (seen["status"], seen["code"], seen["message"]) == (409, "job_running", "busy")
    assert seen["params"] == {"reason": "import"}
    assert seen["html"] == [502, "unknown", {"code": "502"}]


@needs_node
def test_a_dropped_connection_is_status_zero_network():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const done = outcome(mod.postFiles("/up", [file("a.png")]));
FakeXhr.last.handlers.error();
const { error } = await done;
return [error.status, error.code, error.message];
""",
    )
    assert seen == [0, "network", "ui.error.network"]


@needs_node
def test_aborting_the_signal_cancels_the_request_with_the_aborted_code():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const control = new AbortController();
const done = outcome(mod.postFiles("/up", [file("a.png")], { signal: control.signal }));
const before = FakeXhr.last.aborted;
control.abort();
const { error } = await done;
return { before, aborted: FakeXhr.last.aborted, status: error.status, code: error.code };
""",
    )
    assert seen == {"before": False, "aborted": True, "status": 0, "code": "aborted"}


@needs_node
def test_a_signal_already_aborted_rejects_without_sending_anything():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const control = new AbortController();
control.abort();
const { error } = await outcome(mod.postFiles("/up", [file("a.png")], { signal: control.signal }));
return { code: error.code, sent: FakeXhr.last.sent };
""",
    )
    assert seen == {"code": "aborted", "sent": None}
