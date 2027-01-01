# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "video-dialog.js")

PLAN = '{ video: { name: "walk.mp4", fps: 25, frames: 300, duration: 12, width: 640, height: 480 }, plan: { every_frames: null, every_seconds: 1, start: 0, end: null, max_frames: 1000, count: 12, first: 0, last: 275, capped: false }, thumbs: [{ frame: 0, time: 0, image: "data:image/jpeg;base64,AA" }, { frame: 150, time: 6, image: "data:image/jpeg;base64,AB" }] }'

PAGE = """
const requests = [];
let reply = { ok: true, status: 200, data: PLAN };
globalThis.fetch = async (url, init = {}) => {
  requests.push({ url: String(url), body: init.body ? JSON.parse(init.body) : null });
  return { ok: reply.ok, status: reply.status, json: async () => reply.data, headers: new Headers() };
};
const open = (tasks = []) => {
  const started = [];
  const s = mod.videoDialog("p1", tasks, (job) => started.push(job));
  return { s, started };
};
const field = () => document.querySelector("#video-path");
const choose = async (path) => {
  field().value = path;
  field().dispatchEvent(new Event("change"));
  await tick(); await tick(); await tick();
};
const press = async () => {
  document.querySelectorAll(".dialog-foot button").at(-1).click();
  await tick(); await tick(); await tick();
};
""".replace("PLAN", PLAN)


@needs_node
def test_browse_lists_the_videos_of_a_folder():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply = { ok: true, status: 200, data: { path: "/v", parent: "/", home: "/h", drives: [], truncated: false, entries: [] } };
        open();
        field().value = "/v/walk.mp4";
        document.querySelector("#video-picker-browse").click();
        await tick();
        return requests.at(-1).url;
        """,
    )
    assert "files=videos" in shown


@needs_node
def test_a_chosen_video_shows_its_plan_one_frame_per_second_and_a_strip_of_frames():
    """The first request sends no step and no most; the plan answered by the server fills both fields."""
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open();
        await choose(" /v/walk.mp4 ");
        return { body: requests[0].body, url: requests[0].url, hidden: document.querySelector("#video-plan").hidden,
          count: document.querySelector("#video-count").textContent, thumbs: document.querySelectorAll(".video-thumb").length,
          capped: document.querySelector("#video-capped").hidden,
          step: document.querySelector("#video-step").value, most: document.querySelector("#video-most").value };
        """,
    )
    assert shown["url"] == "/api/projects/p1/images/import-video/plan"
    assert shown["body"] == {
        "path": "/v/walk.mp4",
        "start": 0,
        "end": None,
        "skip_similar": True,
        "thumbs": 6,
    }
    assert shown["step"] == "1" and shown["most"] == "1000"
    assert shown["hidden"] is False and shown["count"] == "ui.data.video.per_second"
    assert shown["thumbs"] == 2 and shown["capped"] is True


@needs_node
def test_the_advanced_choices_go_in_the_plan_and_a_wrong_number_reads_nothing():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { s } = open();
        field().value = "/v/walk.mp4";
        document.querySelector("#video-by-frames").checked = true;
        document.querySelector("#video-step").value = "10";
        document.querySelector("#video-start").value = "2";
        document.querySelector("#video-end").value = "8.5";
        document.querySelector("#video-most").value = "50";
        await mod.readPlan(s);
        const sent = requests.at(-1).body;
        document.querySelector("#video-step").value = "0";
        await mod.readPlan(s);
        return { sent, after: requests.length, error: document.querySelector("#video-error").textContent,
          invalid: document.querySelector("#video-step").getAttribute("aria-invalid") };
        """,
    )
    assert shown["sent"] == {
        "path": "/v/walk.mp4",
        "start": 2,
        "end": 8.5,
        "max_frames": 50,
        "every_frames": 10,
        "skip_similar": True,
        "thumbs": 6,
    }
    assert shown["after"] == 1 and shown["error"] == "ui.data.video.invalid" and shown["invalid"] == "true"


@needs_node
def test_the_count_says_the_step_in_its_own_words():
    shown = dom_run(
        MODULE,
        """
        return [mod.countText({ every_frames: 5, every_seconds: 1, count: 3 }), mod.countText({ every_frames: null, every_seconds: 1, count: 3 }),
          mod.countText({ every_frames: null, every_seconds: 2.5, count: 3 })];
        """,
    )
    assert shown == ["ui.data.video.per_frames", "ui.data.video.per_second", "ui.data.video.per_seconds"]


@needs_node
def test_without_the_video_component_the_dialog_offers_the_shared_install_box_and_then_reads_the_plan():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        let installed = false;
        globalThis.fetch = async (url, init = {}) => {
          const path = String(url);
          requests.push({ url: path, body: init.body ? JSON.parse(init.body) : null });
          const answer = (status, data) => ({ ok: status < 400, status, json: async () => data, headers: new Headers() });
          if (path === "/api/envs") return answer(200, { ml: { kind: "venv", can_install: true, extras: ["ml"], components: [{ id: "video", licences: ["Apache-2.0"] }] } });
          if (path.startsWith("/api/jobs?")) return answer(200, { jobs: [] });
          if (path === "/api/ml/install-extra") { installed = true; return answer(202, { id: "j9", state: "queued" }); }
          if (path === "/api/jobs/j9") return answer(200, { id: "j9", state: "done" });
          return installed ? answer(200, PLAN) : answer(409, { code: "video_extra_missing", detail: "Missing" });
        };
        open();
        await choose("/v/walk.mp4");
        const offer = document.querySelector("#video-extra");
        const shared = { box: Boolean(offer.querySelector(".install-extra .install-box")), facts: [...offer.querySelectorAll("li")].map((li) => li.textContent) };
        const error = document.querySelector("#video-error").textContent;
        const start = document.querySelectorAll(".dialog-foot button").at(-1);
        const waiting = start.disabled;
        offer.querySelector(".install-box button").click();
        for (let i = 0; i < 12; i += 1) await tick();
        return { offered: !offer.hidden || shared.box, shared, error, waiting, ready: !start.disabled, install: requests.find((r) => r.url === "/api/ml/install-extra").body,
          hidden: offer.hidden, plan: document.querySelector("#video-plan").hidden };
        """.replace("PLAN", PLAN),
    )
    assert shown["offered"] is True and shown["error"] == ""
    assert shown["shared"] == {
        "box": True,
        "facts": ["ui.components.install.extra_licence", "ui.models.install.job"],
    }
    assert shown["install"] == {"extra": "video", "consent": True}
    assert shown["hidden"] is True and shown["plan"] is False
    assert shown["waiting"] is True and shown["ready"] is True


@needs_node
def test_start_queues_the_import_with_the_plan_and_the_task_and_remembers_the_video():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { started } = open([{ name: "Task 1" }]);
        field().value = "/v/walk.mp4";
        document.querySelector("#video-task-name").value = "Walk";
        reply = { ok: true, status: 202, data: { id: "job1" } };
        await press();
        await new Promise((done) => setTimeout(done, 5));
        return { sent: requests.at(-1), started, saved: localStorage.getItem("cl.import_video:p1"),
          closed: document.querySelector("dialog") === null };
        """,
    )
    assert shown["sent"]["url"] == "/api/projects/p1/images/import-video"
    body = shown["sent"]["body"]
    assert body["path"] == "/v/walk.mp4" and "every_seconds" not in body and body["task_name"] == "Walk"
    assert "thumbs" not in body
    assert (
        shown["started"] == [{"id": "job1"}] and shown["saved"] == "/v/walk.mp4" and shown["closed"] is True
    )


@needs_node
def test_nearly_equal_frames_are_skipped_unless_the_box_is_cleared():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open([{ name: "Task 1" }]);
        await choose("/v/walk.mp4");
        const box = document.querySelector("#video-similar");
        const hint = document.querySelector("#video-similar-hint");
        const before = { checked: box.checked, hint: hint.hidden, said: hint.textContent };
        box.checked = false;
        box.dispatchEvent(new Event("change"));
        reply = { ok: true, status: 202, data: { id: "job1" } };
        await press();
        return { before, hint: hint.hidden, sent: requests.at(-1).body.skip_similar };
        """,
    )
    assert shown["before"] == {"checked": True, "hint": False, "said": "ui.data.video.similar_hint"}
    assert shown["hint"] is True and shown["sent"] is False


@needs_node
def test_an_empty_path_is_refused_without_calling_the_server():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open();
        await press();
        return { requests: requests.length, error: document.querySelector("#video-error").textContent,
          open: document.querySelector("dialog") !== null };
        """,
    )
    assert shown == {"requests": 0, "error": "ui.data.video.empty", "open": True}


@needs_node
def test_a_refused_video_is_written_under_the_field():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply = { ok: false, status: 422, data: { code: "video_type_unsupported", detail: "Not a video" } };
        open();
        await choose("/v/notes.txt");
        return { error: document.querySelector("#video-error").textContent, invalid: field().getAttribute("aria-invalid"),
          plan: document.querySelector("#video-plan").hidden };
        """,
    )
    assert shown == {"error": "Not a video", "invalid": "true", "plan": True}


@needs_node
def test_pressing_start_before_the_plan_found_the_component_missing_says_why_and_keeps_the_focus_in_the_dialog():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply = { ok: false, status: 409, data: { code: "video_extra_missing", detail: "Missing" } };
        open();
        field().value = "/v/walk.mp4";
        await press();
        return { error: document.querySelector("#video-error").textContent, offer: !document.querySelector("#video-extra").hidden,
          focus: document.activeElement === field() };
        """,
    )
    assert shown == {"error": "ui.data.video.extra_first", "offer": True, "focus": True}
