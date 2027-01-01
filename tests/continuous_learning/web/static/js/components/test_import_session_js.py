import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "import-session.js")

UPLOAD = """
const sent = [];
const asked = [];
globalThis.XMLHttpRequest = class {
  constructor() { this.listeners = {}; this.upload = { addEventListener: () => {} }; }
  open() {}
  setRequestHeader() {}
  addEventListener(name, listener) { this.listeners[name] = listener; }
  abort() {}
  send(form) {
    const fields = {};
    for (const [name, value] of form.entries()) {
      if (name !== "files" && name !== "paths") fields[name] = value;
    }
    sent.push(fields);
    this.status = 200;
    this.responseText = JSON.stringify({ id: "j" + sent.length });
    this.listeners.load();
  }
};
globalThis.fetch = async (url, init = {}) => {
  asked.push([init.method ?? "GET", url, init.body ? JSON.parse(init.body) : null]);
  const number = Number(String(url).split("/j").pop());
  const job = { id: "j" + number, state: number === 2 ? SECOND_STATE : "done", params: { source: "upload" },
    progress: { done: 1, total: 1 },
    result: { counts: { added: 1 }, task: { id: 4, name: "A", images: 1, open: true } } };
  return { ok: true, status: 200, headers: new Headers(), json: async () => job };
};
const files = Array.from({ length: 201 }, (_, i) => new File(["x"], "f" + i + ".jpg"));
const upload = mod.uploadFiles("p1", files,
  { onChange: () => {}, signal: new AbortController().signal, taskName: "A", jobSize: 20 });
await upload.finished;
return { sent, closed: asked.filter(([method]) => method === "PATCH") };
"""


def run_upload(second_state):
    """Upload 201 files (two batches) whose second import job ends in `second_state`."""
    return dom_run(MODULE, f"const SECOND_STATE = {json.dumps(second_state)};\n" + UPLOAD)


@needs_node
def test_uploads_open_the_task_with_the_first_batch_and_close_it_with_the_last():
    result = run_upload("done")
    first, last = result["sent"]
    assert first == {"detect_masks": "true", "task_name": "A", "job_size": "20", "open": "true"}
    assert last == {
        "detect_masks": "true",
        "task": "4",
    }  # empty fields are not sent; no `open` closes the task
    assert result["closed"] == []


@needs_node
def test_a_failed_upload_closes_the_task_it_opened():
    result = run_upload("failed")
    assert len(result["sent"]) == 2
    assert result["closed"] == [["PATCH", "/api/projects/p1/tasks/4", {"open": False}]]


@needs_node
def test_the_batches_of_an_upload_make_the_task_open_append_to_it_and_close_it():
    expression = (
        '[batchFields({taskId: null, last: false, taskName: "A", jobSize: 20}),'
        ' batchFields({taskId: 3, last: false, taskName: "A", jobSize: 20}),'
        ' batchFields({taskId: 3, last: true, taskName: "A", jobSize: 20}),'
        " batchFields({taskId: null, last: true, taskName: null, jobSize: null})]"
    )
    first, middle, last, single = node_json(("components", "import-session.js"), "batchFields", expression)
    assert first == {"task": None, "task_name": "A", "job_size": 20, "open": True}
    assert middle == {"task": 3, "task_name": None, "job_size": None, "open": True}
    assert last == {"task": 3, "task_name": None, "job_size": None, "open": None}  # no `open` closes the task
    assert single == {"task": None, "task_name": None, "job_size": None, "open": None}


@needs_node
def test_the_report_after_a_reload_adds_up_every_batch_of_the_task():
    expression = """(() => {
  const job = (id, added, images) => ({
    id, state: "done", params: {source: "upload"},
    result: {counts: {added, duplicates: 0, refused: 0, ignored: 0, total: added, masks: 0, masks_unsure: 0},
             task: {id: 4, name: "Upload test", images, open: false}},
  });
  const first = job("a", 200, 200), last = job("b", 10, 210);
  const report = reportOfLast(last, [last, first]);
  const alone = reportOfLast(last, [last]);
  return [report.counts.added, report.task.images, report.task.name, report.jobId, alone.counts.added];
})()"""
    result = node_json(("components", "import-session.js"), "reportOfLast", expression)
    assert result == [210, 210, "Upload test", "b", 10]


@needs_node
def test_the_report_of_a_video_counts_the_frames_it_skipped():
    expression = """(() => {
  const job = { id: "v", state: "done", params: {source: "video", path: "/v/walk.mp4"},
    result: {counts: {added: 8, duplicates: 0, refused: 0, ignored: 0, total: 8, masks: 0, masks_unsure: 0},
             video: {id: "abc", taken: 8, skipped: 12}} };
  const folder = { ...job, params: {source: "folder"}, result: {counts: {added: 3, total: 3}} };
  return [reportOfLast(job, [job]).counts.similar, reportOfLast(folder, [folder]).counts.similar];
})()"""
    assert node_json(("components", "import-session.js"), "reportOfLast", expression) == [12, 0]
