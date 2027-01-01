# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("components", "curation", "curation-embed.js")


@needs_node
def test_the_empty_state_of_the_map_has_a_lead_one_button_and_a_note():
    shown = dom_run(
        MODULE,
        """
        const block = mod.embedBlock(async () => {});
        return {
          classes: block.className,
          paragraphs: block.querySelectorAll("p").map((p) => p.textContent),
          buttons: block.querySelectorAll("button").map((b) => b.textContent),
          icon: block.querySelectorAll(".empty-icon").length,
        };
        """,
    )
    assert shown["paragraphs"] == [
        "ui.curation.map.empty_lead",
        "",
        "",
        "ui.curation.map.empty_note",
    ]  # the alert and the progress line are empty
    assert shown["buttons"] == ["ui.curation.embed_run"] and shown["icon"] == 1
    assert "cur-embed-block" in shown["classes"]


@needs_node
def test_the_embed_button_is_disabled_while_the_job_runs_and_works_again_after_it():
    shown = dom_run(
        MODULE,
        """
        let finish;
        let runs = 0;
        const block = mod.embedBlock(() => new Promise((done) => { runs += 1; finish = done; }));
        const button = block.querySelector("button");
        button.click();
        const during = button.disabled;
        finish();
        await tick();
        return { during, after: button.disabled, runs };
        """,
    )
    assert shown == {"during": True, "after": False, "runs": 1}


@needs_node
def test_the_embed_button_is_enabled_again_when_the_job_fails():
    shown = dom_run(
        MODULE,
        """
        const block = mod.embedBlock(async () => { throw new Error("failed"); });
        const button = block.querySelector("button");
        process.on("unhandledRejection", () => {});
        button.click();
        await tick();
        return button.disabled;
        """,
    )
    assert shown is False


@needs_node
def test_a_failed_embed_job_says_why_in_the_block_and_the_button_retries():
    shown = dom_run(
        MODULE,
        """
        const block = mod.embedBlock(async () => "no network");
        const button = block.querySelector("button");
        const alert = block.querySelector("[role=alert]");
        const before = alert.hidden;
        button.click();
        await tick();
        return { before, hidden: alert.hidden, text: alert.textContent, button: button.textContent };
        """,
    )
    assert shown == {
        "before": True,
        "hidden": False,
        "text": "ui.curation.embed_failed",
        "button": "ui.retry",
    }


@needs_node
def test_the_checks_that_need_the_embeddings_say_they_are_made_on_the_map_tab_and_open_it():
    shown = dom_run(
        MODULE,
        """
        const alone = mod.embedNote();
        const tab = document.createElement("button");
        tab.setAttribute("id", "data-tab-map");
        tab.setAttribute("aria-selected", "false");
        let opened = 0;
        tab.addEventListener("click", () => { opened += 1; });
        document.body.append(tab);
        const note = mod.embedNote();
        note.querySelector("button").click();
        tab.setAttribute("aria-selected", "true");
        const onMap = mod.embedNote();
        const buttons = (node) => node.querySelectorAll("button").length;
        return { alone: [alone.textContent, buttons(alone)], open: note.querySelector("button").textContent, opened, onMap: buttons(onMap) };
        """,
    )
    assert shown["alone"] == ["ui.curation.embed_on_map", 0]  # no Map tab: nothing to open
    assert shown["open"] == "ui.curation.open_map" and shown["opened"] == 1
    assert shown["onMap"] == 0  # the Map tab is already shown


FETCH = """
const asked = [];
const answer = (body) => ({ status: 200, ok: true, headers: { get: () => null }, json: async () => body });
const stubJobs = (running, ended) => {
  globalThis.fetch = async (url, options = {}) => {
    asked.push(`${options.method ?? "GET"} ${url}`);
    if (String(url).startsWith("/api/jobs?")) {
      return answer({ jobs: running ? [running] : [], total: running ? 1 : 0 });
    }
    return answer(ended);
  };
};
"""


@needs_node
def test_the_progress_line_says_queued_waiting_downloading_or_how_many_images_are_done():
    shown = dom_run(
        MODULE,
        """
        return [
          mod.embedProgressText({ state: "queued", progress: { done: 0, total: 0 } }),
          mod.embedProgressText({ state: "queued", ahead: 2, progress: { done: 0, total: 0 } }),
          mod.embedProgressText({ state: "running", progress: { done: 3, total: 9, phase: "download" } }),
          mod.embedProgressText({ state: "running", progress: { done: 3, total: 9, phase: null } }),
          mod.embedProgressText({ state: "running", progress: { done: 0, total: 0 } }),
        ];
        """,
    )
    assert shown == [
        "ui.curation.embed_queued",
        "ui.curation.embed_waiting",
        "ui.curation.embed_downloading",
        "ui.curation.embed_progress",
        "ui.curation.embed_started",
    ]


@needs_node
def test_a_block_drawn_while_the_job_runs_follows_it_with_the_button_off():
    shown = dom_run(
        MODULE,
        FETCH
        + """
        stubJobs({ id: "j1", state: "running", progress: { done: 2, total: 5 } }, {});
        let finish;
        const block = mod.embedBlock((onProgress) => new Promise((done) => {
          onProgress({ state: "running", progress: { done: 2, total: 5 } });
          finish = done;
        }), "p1");
        await tick(); await tick();
        const button = block.querySelector("button");
        const status = block.querySelector(".cur-embed-progress");
        const during = { off: button.disabled, hidden: status.hidden, text: status.textContent };
        finish(null);
        await tick();
        return { during, after: { off: button.disabled, hidden: status.hidden }, asked };
        """,
    )
    assert shown["during"] == {"off": True, "hidden": False, "text": "ui.curation.embed_progress"}
    assert shown["after"] == {"off": False, "hidden": True}
    assert shown["asked"] == ["GET /api/jobs?project=p1&kind=ml_embed&state=queued&state=running"]


@needs_node
def test_running_the_embed_joins_the_job_that_runs_instead_of_queueing_another():
    shown = dom_run(
        MODULE,
        FETCH
        + """
        stubJobs({ id: "j1", state: "running", progress: { done: 1, total: 2 } },
                 { id: "j1", state: "done", progress: { done: 2, total: 2 } });
        const seen = [];
        const result = await mod.runEmbed("p1", new AbortController().signal, (job) => seen.push(job.id));
        return { result, posts: asked.filter((line) => line.startsWith("POST")).length, seen };
        """,
    )
    assert shown["result"] == {"done": True, "failed": None}
    assert shown["posts"] == 0
    assert shown["seen"] == ["j1"]


@needs_node
def test_a_second_block_joins_the_run_of_the_first_and_takes_its_progress():
    shown = dom_run(
        MODULE,
        FETCH
        + """
        stubJobs({ id: "j1", state: "running", progress: { done: 1, total: 2 } },
                 { id: "j1", state: "done", progress: { done: 2, total: 2 } });
        const s = { project: { id: "p1" }, embedding: null, embedProgress: null, signal: new AbortController().signal };
        let reloads = 0;
        const first = [];
        const second = [];
        const a = mod.joinEmbed(s, (job) => first.push(job.id), async () => { reloads += 1; });
        const b = mod.joinEmbed(s, (job) => second.push(job.id), async () => { reloads += 1; });
        const same = a === b;
        await a;
        return { same, reloads, first: first.length, second: second.length, left: s.embedding };
        """,
    )
    assert shown == {"same": True, "reloads": 1, "first": 0, "second": 1, "left": None}


@needs_node
def test_a_missing_component_is_named_in_the_block_with_its_install_button_and_no_toast():
    shown = dom_run(
        MODULE,
        """
        const answer = (status, body) => ({ status, ok: status < 400, headers: { get: () => null }, json: async () => body });
        const ml = { kind: "managed", extras: [], components: [{ id: "ml", licences: ["Apache-2.0"], source: "" }] };
        const families = [{ id: "f1", name: { en: "Net" }, extra: "ml", status: "needs_extra", can_install: true, missing: ["torch"], licence: { code: "Apache-2.0" } }];
        globalThis.fetch = async (url, options = {}) => {
          if (options.method === "POST") return answer(409, { code: "component_not_installed", params: { extra: "ml", component: "dinov2" } });
          if (url === "/api/envs") return answer(200, { ml });
          if (url === "/api/families") return answer(200, { families });
          return answer(200, { jobs: [] });
        };
        const s = { project: { id: "p1" }, embedding: null, embedProgress: null, signal: new AbortController().signal };
        const block = mod.embedBlock((onProgress) => mod.joinEmbed(s, onProgress, async () => {}), "p1");
        await tick();
        block.querySelector("button.cur-embed").click();
        for (let n = 0; n < 8; n += 1) await tick();
        const needs = block.querySelector("[data-needs-component]");
        return { hidden: needs.hidden, text: needs.querySelector("p").textContent, install: needs.querySelectorAll(".install-box button").length > 0,
          alert: block.querySelector("[role=alert]").hidden, toasts: document.querySelectorAll(".toast").length };
        """,
    )
    assert shown == {
        "hidden": False,
        "text": "ui.curation.needs_component",
        "install": True,
        "alert": True,
        "toasts": 0,
    }


@needs_node
def test_leaving_the_screen_stops_the_wait_for_the_embed_job_and_does_not_read_the_tab_again():
    shown = dom_run(
        MODULE,
        FETCH
        + """
        stubJobs({ id: "j1", state: "running", progress: { done: 1, total: 2 } },
                 { id: "j1", state: "running", progress: { done: 1, total: 2 } });
        const controller = new AbortController();
        const s = { project: { id: "p1" }, embedding: null, embedProgress: null, signal: controller.signal };
        let reloads = 0;
        const clock = fakeClock();
        const run = mod.joinEmbed(s, () => {}, async () => { reloads += 1; });
        await tick();
        controller.abort();
        await clock.advance(1200);
        await run;
        const polls = asked.filter((line) => line.startsWith("GET /api/jobs/j1")).length;
        await clock.advance(1200);
        return { reloads, later: asked.filter((line) => line.startsWith("GET /api/jobs/j1")).length - polls };
        """,
    )
    assert shown == {"reloads": 0, "later": 0}


@needs_node
def test_a_queued_embed_job_says_it_waits_and_never_says_done():
    shown = dom_run(
        MODULE,
        FETCH
        + """
        stubJobs(null, { id: "j2", state: "queued", progress: { done: 0, total: 0 } });
        const region = document.createElement("div");
        region.id = "toasts";
        document.body.append(region);
        const controller = new AbortController();
        const run = mod.runEmbed("p1", controller.signal);
        for (let n = 0; n < 4; n += 1) await tick();
        controller.abort();
        await run;
        const toast = document.querySelector(".toast");
        return { text: toast.querySelector(".toast-message").textContent, word: toast.querySelectorAll(".toast-kind").length };
        """,
    )
    assert shown == {"text": "ui.curation.embed_queued", "word": 0}


@needs_node
def test_the_embed_status_shows_only_once_the_job_is_queued_and_not_behind_the_consent():
    shown = dom_run(
        MODULE,
        """
        let progress;
        let finish;
        const block = mod.embedBlock((onProgress) => new Promise((done) => { progress = onProgress; finish = done; }));
        const status = block.querySelector(".cur-embed-progress");
        block.querySelector("button").click();
        const asking = status.hidden;  // the weights consent is still open
        progress({ state: "queued", progress: {} });
        const queued = status.hidden;
        finish(null);
        await tick();
        return { asking, queued, ended: status.hidden };
        """,
    )
    assert shown == {"asking": True, "queued": False, "ended": True}


@needs_node
def test_the_line_over_a_partial_map_says_how_many_images_are_missing_and_embeds_them():
    shown = dom_run(
        MODULE,
        """
        let runs = 0;
        const block = mod.partialBlock(async () => { runs += 1; }, "p1", { count: 60, total: 65 });
        block.querySelector("button").click();
        await tick();
        return { text: block.querySelector("p").textContent, runs, buttons: block.querySelectorAll("button").length };
        """,
    )
    assert shown == {"text": "ui.curation.map.partial", "runs": 1, "buttons": 1}


def test_the_empty_map_draws_points_not_the_layers_of_the_similar_check():
    script = read_static("js", "components", "curation", "curation-embed.js")
    assert 'icon("scatter")' in script and 'icon("layers")' not in script
