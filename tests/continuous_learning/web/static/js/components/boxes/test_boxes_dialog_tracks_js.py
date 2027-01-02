# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "boxes-dialog-tracks.js")

SETUP = """
const calls = [];
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
let answer = { status: 200, body: {} };
let jobs = {};  // the answer of GET /api/jobs/<id>, by url
globalThis.fetch = async (url, init) => {
  if (url in jobs) {
    return { ok: true, status: 200, headers: new Headers(), json: async () => jobs[url] };
  }
  calls.push({ url, body: JSON.parse(init.body ?? "null") });
  return { ok: answer.status < 400, status: answer.status, headers: new Headers(), json: async () => answer.body };
};
const PROJECT = { id: "p1", name: "Cats", type: "detection", classes: [{ id: "c1", name: "car", color: "#ff0000" }] };
const dialog = () => document.body.querySelector("dialog");
const PREVIEW = {
  format: "mot", video: { id: "v1", name: "street.mp4", frames: 30 }, tracks: 2, boxes: 40, held: 3,
  refused: { box_outside: 2 }, replaced: 5,
  names: [
    { name: "car", boxes: 30, suggestion: { action: "existing", class_id: "c1", name: null } },
    { name: "bus", boxes: 10, suggestion: { action: "new", class_id: null, name: "bus" } },
  ],
};
const STATE = { path: "/clips/seq", confirmed: true, type: "detection" };
"""


@needs_node
def test_the_preview_names_the_video_the_tracks_and_what_would_be_replaced():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.openTracksPreview(PROJECT, STATE, PREVIEW, () => 1, [], () => 1);
        const d = dialog();
        return {
          title: d.querySelector(".dialog-title").textContent,
          text: d.querySelector(".labeled-facts").textContent,
          notes: d.querySelectorAll(".muted, .report-note").map((n) => n.textContent),
          columns: d.querySelectorAll("th[scope=col]").map((h) => h.dataset.col),
          buttons: d.querySelectorAll(".dialog-foot button").map((b) => b.textContent),
          summary: d.querySelector(".labeled-summary").textContent,
        };
        """,
    )
    assert shown["title"] == "ui.tracksimport.preview_title"
    assert shown["text"] == "ui.tracksimport.facts"
    assert shown["notes"][:3] == [
        "ui.tracksimport.held",
        "ui.tracksimport.replaced",
        "ui.tracksimport.refused",
    ]
    assert shown["columns"] == ["name", "boxes", "class"]
    assert shown["buttons"] == ["ui.labeled.back", "ui.labeled.apply"]
    assert shown["summary"].startswith("ui.boximport.summary")


@needs_node
def test_apply_queues_the_job_with_the_suggested_choices_and_reports_its_result():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const result = { video: PREVIEW.video, frames: { set: 25, replaced: 5, same: 0 }, boxes: 40, held: 3, tracks: 2, skipped: 0, refused: {}, failed: 0, classes_created: ["bus"], cancelled: false };
        answer = { status: 202, body: { id: "j1", kind: "import_tracks", state: "queued" } };
        jobs = { "/api/jobs/j1": { id: "j1", kind: "import_tracks", state: "done", result } };
        const results = [];
        mod.openTracksPreview(PROJECT, STATE, PREVIEW, () => 1, [], (ended) => results.push(ended));
        const d = dialog();
        d.querySelector(".dialog-foot .btn-primary").click();
        for (let n = 0; n < 6; n += 1) await tick();
        return { calls, results, open: d.isConnected, toasts: region.children.map((toast) => toast.textContent) };
        """,
    )
    assert shown["calls"] == [
        {
            "url": "/api/projects/p1/labeled-import/tracks",
            "body": {
                "path": "/clips/seq",
                "confirmed": True,
                "type": "detection",
                "choices": [
                    {"name": "car", "action": "existing", "class_id": "c1"},
                    {"name": "bus", "action": "new", "new_name": "bus"},
                ],
                "all_listed": True,
            },
        }
    ]
    assert [r["classes_created"] for r in shown["results"]] == [["bus"]]
    assert shown["open"] is False
    assert shown["toasts"] == ["ui.tracksimport.queued", "ui.tracksimport.done"]


@needs_node
def test_a_failed_job_says_why_and_a_cancelled_one_only_refreshes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const results = [];
        mod.finishJob({ state: "failed", error_code: "file_not_found", error_params: { path: "x" } }, (r) => results.push(r));
        mod.finishJob({ state: "cancelled", result: { classes_created: [] } }, (r) => results.push(r));
        mod.finishJob(null, (r) => results.push(r));
        return { results: results.length, toasts: region.children.map((toast) => toast.textContent) };
        """,
    )
    assert shown["results"] == 1
    assert len(shown["toasts"]) == 1 and shown["toasts"][0] != "ui.tracksimport.done"


@needs_node
def test_a_refusal_stays_in_the_dialog_and_nothing_refreshes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        answer = { status: 422, body: { code: "track_video_frames", message: "no", params: { name: "street.mp4", project_frames: 30, file_frames: 31 } } };
        const results = [];
        mod.openTracksPreview(PROJECT, STATE, PREVIEW, () => 1, [], (result) => results.push(result));
        const d = dialog();
        d.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        await tick();
        return { open: d.isConnected, failure: d.querySelector(".field-error").textContent, results: results.length, button: d.querySelector(".dialog-foot .btn-primary").textContent };
        """,
    )
    assert shown["open"] is True
    assert shown["failure"] != ""
    assert shown["results"] == 0
    assert shown["button"] == "ui.labeled.apply"


@needs_node
def test_the_result_line_says_what_was_set_and_what_was_left_out():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const base = { video: PREVIEW.video, frames: { set: 1, replaced: 2, same: 3 }, boxes: 4, tracks: 5, skipped: 0, failed: 0 };
        return [mod.resultText(base), mod.resultText({ ...base, skipped: 2, failed: 1 })];
        """,
    )
    assert shown == [
        "ui.tracksimport.done",
        "ui.tracksimport.done ui.tracksimport.done_skipped ui.tracksimport.done_failed",
    ]
