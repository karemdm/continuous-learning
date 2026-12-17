from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "export-card.js")

SETUP = """
const calls = [];
let respond = () => ({});
globalThis.fetch = async (path, init = {}) => {
  calls.push({ path, method: init.method ?? "GET" });
  const out = respond(path, init);
  const status = out?.status ?? 200;
  return { status, ok: status < 400, headers: { get: () => null }, json: async () => out?.body ?? out };
};
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const copied = [];
Object.defineProperty(globalThis, "navigator", {
  configurable: true, value: { clipboard: { writeText: async (text) => { copied.push(text); } } },
});
const cancelled = [];
const dismissed = [];
const make = () => mod.createExportCard({ onCancel: (id) => cancelled.push(id),
  onDismiss: (id) => dismissed.push(id) });
const running = (over = {}) => ({
  id: "j1", kind: "export_dataset", state: "running", params: { folder: "/out" }, progress: { done: 1,
    total: 4 }, ...over,
});
const ended = (counts = { images: 12, labeled: 10, unlabeled: 2 }, over = {}) => ({
  id: "j1", kind: "export_dataset", state: "done", params: { layout: "folders", folder: "/out" },
  result: { layout: "folders", folder: "/out", counts }, ...over,
});
const text = (card, selector) => card.element.querySelector(selector)?.textContent;
const figures = (card) => [...card.element.querySelectorAll(".figure")].map((f) => [
  f.querySelector(".figure-label").textContent,
    Number(f.querySelector(".figure-value").textContent.replace(/[^0-9]/g, "")),
]);
"""


@needs_node
def test_finding_exports_separates_the_one_that_runs_from_the_last_one_that_ended():
    script = (
        SETUP
        + """
    respond = () => ({ jobs: [
      { id: "a", kind: "import_images", state: "running" }, { id: "b", kind: "export_dataset",
        state: "done" },
      { id: "c", kind: "export_dataset", state: "running" }, { id: "d", kind: "export_dataset",
        state: "failed" } ] });
    const found = await mod.findExports("proj 1");
    respond = () => ({ jobs: [] });
    const none = await mod.findExports("p");
    return { running: found.running.id, last: found.last.id, path: calls[0].path, none };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "running": "c",
        "last": "b",
        "path": "/api/jobs?project=proj%201",
        "none": {"running": None, "last": None},
    }


@needs_node
def test_cancelling_posts_to_the_job_and_a_job_that_already_ended_is_not_an_error():
    script = (
        SETUP
        + """
    await mod.cancelExport("j1");
    respond = () => ({ status: 409, body: { code: "unknown", params: {} } });
    await mod.cancelExport("j1");
    respond = () => ({ status: 500, body: { code: "unknown", params: {} } });
    const refused = await mod.cancelExport("j1").then(() => "returned", (error) => error.status);
    return { post: calls[0], refused };
    """
    )
    assert dom_run(MODULE, script) == {
        "post": {"path": "/api/jobs/j1/cancel", "method": "POST"},
        "refused": 500,
    }


@needs_node
def test_following_an_export_updates_the_card_with_each_state_and_gives_back_the_ended_job():
    script = (
        SETUP
        + """
    respond = () => ended();
    const seen = [];
    const result = await mod.followExport(running(), { update: (job) => seen.push(job.state) },
      new AbortController().signal);
    return { seen, state: result.state };
    """
    )
    assert dom_run(MODULE, script) == {"seen": ["running", "done"], "state": "done"}


@needs_node
def test_the_card_is_hidden_until_a_job_arrives_and_hide_removes_it_again():
    script = (
        SETUP
        + """
    const card = make();
    const first = card.element.hidden;
    card.update(running());
    const shown = card.element.hidden;
    card.hide();
    return { first, shown, after: card.element.hidden, kids: card.element.childNodes.length };
    """
    )
    assert dom_run(MODULE, script) == {"first": True, "shown": False, "after": True, "kids": 0}


@needs_node
def test_a_running_export_shows_its_title_target_progress_and_a_cancel_button():
    script = (
        SETUP
        + """
    const card = make();
    card.update(running());
    const queued = make();
    queued.update(running({ state: "queued" }));
    card.element.querySelector("button").click();
    return {
      classes: card.element.className, title: text(card, ".import-title"), to: text(card, ".import-source"),
      bar: card.element.querySelector("progress").value, line: text(card, ".import-line"),
      queued: text(queued, ".import-title"), cancelled,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "classes": "import-card export-card",
        "title": "ui.export.card.running",
        "to": "ui.export.card.to",
        "bar": 25,
        "line": "ui.data.import.progress",
        "queued": "ui.export.card.queued",
        "cancelled": ["j1"],
    }


@needs_node
def test_progress_updates_move_the_bar_without_rebuilding_the_cancel_button():
    script = (
        SETUP
        + """
    const card = make();
    card.update(running());
    const button = card.element.querySelector("button");
    card.update(running({ progress: { done: 3, total: 4 } }));
    return { same: card.element.querySelector("button") === button,
      bar: card.element.querySelector("progress").value };
    """
    )
    assert dom_run(MODULE, script) == {"same": True, "bar": 75}


@needs_node
def test_marking_it_cancelling_disables_the_button_and_a_new_job_clears_that():
    script = (
        SETUP
        + """
    const card = make();
    card.update(running());
    card.markCancelling();
    const during = { title: text(card, ".import-title"),
      disabled: card.element.querySelector("button").disabled };
    card.update(running({ id: "j2" }));
    return { during, next: { title: text(card, ".import-title"),
      disabled: card.element.querySelector("button").disabled } };
    """
    )
    found = dom_run(MODULE, script)
    assert found["during"] == {"title": "ui.export.card.cancelling", "disabled": True}
    assert found["next"] == {"title": "ui.export.card.running", "disabled": False}


@needs_node
def test_a_finished_export_shows_the_summary_the_folder_and_the_figures_of_the_counts():
    script = (
        SETUP
        + """
    const card = make();
    card.update(ended());
    return {
      classes: card.element.className, title: text(card, ".export-title"), folder: text(card,
        ".export-folder code"),
      figures: figures(card), more: card.element.querySelector("#export-more").hidden,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["classes"] == "report report-compact report-ok export-card"
    assert found["title"] == "ui.export.card.sum.done" and found["folder"] == "/out"
    assert found["figures"] == [
        ["ui.export.card.images", 12],
        ["ui.export.card.labeled", 10],
        ["ui.export.card.unlabeled", 2],
    ]
    assert found["more"] is True


@needs_node
def test_the_figures_follow_the_kind_of_export_boxes_shapes_masks_and_training_sets():
    script = (
        SETUP
        + """
    const labels = (counts) => {
      const card = make();
      card.update(ended(counts));
      return figures(card).map(([label]) => label.replace("ui.export.card.",
        "").replace("ui.trainset.part.", "part."));
    };
    return {
      boxes: labels({ images: 5, boxes: 9, labeled: 4, unlabeled: 1 }),
      shapes: labels({ images: 5, shapes: 7, labeled: 4, unlabeled: 1, masks: 2,
        kept_to_measure_left_out: 3 }),
      training: labels({ images: 10, train: 6, val: 2, test: 2 }),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "boxes": ["images", "boxes", "labeled_boxes", "unlabeled_boxes"],
        "shapes": ["images", "shapes", "labeled_shapes", "unlabeled_shapes", "masks", "left_out"],
        "training": ["images", "part.train", "part.val", "part.test"],
    }


@needs_node
def test_the_details_hold_the_layout_and_the_notes_for_what_needed_a_look():
    script = (
        SETUP
        + """
    const card = make();
    card.update(ended({ images: 5, labeled: 5, unlabeled: 0, overlapping: 2, multipart: 1,
      without_answer: 3 }));
    return [...card.element.querySelectorAll("#export-more .report-note")].map((p) => p.textContent);
    """
    )
    assert dom_run(MODULE, script) == [
        "ui.export.card.layout",
        "ui.export.card.overlapping",
        "ui.export.card.multipart",
        "ui.export.card.without_answer",
    ]


@needs_node
def test_images_that_could_not_be_copied_turn_the_card_to_a_warning_and_are_listed_with_the_reason():
    script = (
        SETUP
        + """
    const card = make();
    const result = { layout: "folders", folder: "/out", counts: { images: 5, failed: 2 }, failed: [
      { name: "a.png", code: "unknown", params: {} }, { name: "b.png", code: "unknown", params: {} }] };
    card.update(ended(undefined, { result }));
    return {
      classes: card.element.className,
      names: [...card.element.querySelectorAll(".refused-name")].map((n) => n.textContent),
      items: card.element.querySelectorAll(".refused-item").length, summary: text(card,
        ".refused-details summary"),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "classes": "report report-compact report-warn export-card",
        "names": ["a.png", "b.png"],
        "items": 2,
        "summary": "ui.export.card.failed_open",
    }


@needs_node
def test_a_failed_or_cancelled_export_says_nothing_was_left_and_opens_its_details_at_once():
    script = (
        SETUP
        + """
    const failed = make();
    failed.update({ id: "j1", kind: "export_dataset", state: "failed", params: {}, error_code: "unknown",
      error_params: {} });
    const stopped = make();
    stopped.update(ended({}, { state: "cancelled", result: {} }));
    const view = (card) => ({
      classes: card.element.className, title: text(card, ".export-title"),
        more: card.element.querySelector("#export-more").hidden,
      note: text(card, ".report-note"), folder: card.element.querySelector(".export-folder"),
    });
    return { failed: view(failed), stopped: view(stopped) };
    """
    )
    found = dom_run(MODULE, script)
    assert found["failed"] == {
        "classes": "report report-compact report-danger export-card",
        "title": "ui.export.card.failed",
        "more": False,
        "note": "error.unknown ui.export.card.nothing_left",
        "folder": None,
    }
    assert found["stopped"] == {
        "classes": "report report-compact report-warn export-card",
        "title": "ui.export.card.cancelled",
        "more": False,
        "note": "ui.export.card.nothing_left",
        "folder": None,
    }


@needs_node
def test_the_buttons_of_a_finished_card_toggle_the_details_copy_the_folder_and_dismiss_the_job():
    script = (
        SETUP
        + """
    const card = make();
    card.update(ended());
    const [copy, toggle, hide] = card.element.querySelectorAll(".report-actions button");
    toggle.click();
    const opened = { more: card.element.querySelector("#export-more").hidden,
      expanded: toggle.getAttribute("aria-expanded") };
    toggle.click();
    copy.click();
    await tick();
    hide.click();
    return { opened, closed: card.element.querySelector("#export-more").hidden, copied, dismissed,
      toast: region.querySelectorAll(".toast-ok").length };
    """
    )
    found = dom_run(MODULE, script)
    assert found["opened"] == {"more": False, "expanded": "true"}
    assert found["closed"] is True and found["copied"] == ["/out"] and found["dismissed"] == ["j1"]
    assert found["toast"] == 1


@needs_node
def test_refresh_paints_the_card_again_from_the_same_job():
    script = (
        SETUP
        + """
    const card = make();
    card.update(running());
    const button = card.element.querySelector("button");
    card.refresh();
    const buttons = card.element.querySelectorAll("button");
    return buttons[0] !== button && buttons.length === 1;
    """
    )
    assert dom_run(MODULE, script) is True
