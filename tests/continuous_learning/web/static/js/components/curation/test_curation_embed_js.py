from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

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
def test_the_checks_that_need_the_embeddings_say_they_are_made_from_the_map():
    shown = dom_run(
        MODULE,
        """
        const note = mod.embedNote();
        return { text: note.textContent, buttons: note.querySelectorAll("button").length };
        """,
    )
    assert shown == {"text": "ui.curation.embed_on_map", "buttons": 0}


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
def test_the_progress_line_says_waiting_downloading_or_how_many_images_are_done():
    shown = dom_run(
        MODULE,
        """
        return [
          mod.embedProgressText({ state: "queued", progress: { done: 0, total: 0 } }),
          mod.embedProgressText({ state: "running", progress: { done: 3, total: 9, phase: "download" } }),
          mod.embedProgressText({ state: "running", progress: { done: 3, total: 9, phase: null } }),
          mod.embedProgressText({ state: "running", progress: { done: 0, total: 0 } }),
        ];
        """,
    )
    assert shown == [
        "ui.curation.embed_queued",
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
        const result = await mod.runEmbed("p1", (job) => seen.push(job.id));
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
        const s = { project: { id: "p1" }, embedding: null, embedProgress: null };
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
