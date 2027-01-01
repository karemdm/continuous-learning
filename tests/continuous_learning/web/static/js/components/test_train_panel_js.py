# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import (
    JOB_LISTS_LAPSE,
    needs_node,
    node_json,
    read_data_page,
    read_static,
)

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "train-panel.js")

# the server answers what `routes` holds (a part of the path to [status, body]); the panel is built by `panelOf`
SETUP = (
    JOB_LISTS_LAPSE
    + """
Object.defineProperty(Element.prototype, "options", { get() { return this.querySelectorAll("option"); } });
globalThis.location = { hash: "" };
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const requests = [];
const routes = {};
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  requests.push([init.method ?? "GET", path]);
  const found = Object.keys(routes).filter((part) => path.includes(part)).sort((a, b) => b.length - a.length)[0];
  const [status, body] = found === undefined ? [404, { code: "not_found" }] : routes[found];
  return { ok: status < 300, status, headers: new Headers(), json: async () => body };
};
const settle = async () => { for (let i = 0; i < 10; i += 1) await tick(); };
const family = (id, approach, functionality = "classification") => ({ id, group: "dino", approach, functionality, name: { en: id }, variants: [{ id: "s", label: "S" }], defaults: { cpu: { variant: "s", params: { epochs: 10 } } }, params: { properties: {} }, licence: { weights: "apache-2.0", code: "apache-2.0" }, recommended_for: ["cpu"] });
const panelOf = async ({ type = "classification", families = [family("cls-ft", "finetune")], per_class = { c1: 5, c2: 5 }, unit = "examples", runs = [], current = null, inProgress = 0, derived = null, reference = null, images = null, latest = null, suggesting = current ?? latest, fresh = 0, support = Object.values(per_class).reduce((a, b) => a + b, 0) } = {}) => {
  const feed = { runs: () => runs, subscribe() {}, watch: () => () => {}, refresh: async () => {} };
  const ctx = { project: { id: "p0001", type, classes: [{ id: "c1", name: "cat", color: "#f00" }, { id: "c2", name: "dog", color: "#00f" }] }, base: `/api/projects/p0001/types/${type}`,
    signal: new AbortController().signal, feed, devices: { auto: "cpu", ml_python: { ok: true } }, families,
    info: () => ({ state: { per_class, unit, support, latest, auto: null, new_since_last: fresh, derived }, models: [], current, suggesting }),
    reload: async () => {}, openVersion() {}, openRuns() {}, restart() {}, reference, inProgress, images };
  const panel = mod.createTrainPanel(ctx);
  document.body.append(panel.element);
  await settle();
  const side = panel.element.querySelector(".train-side");
  return { panel, side, start: side.querySelector("#train-start"), actions: side.querySelector(".side-actions"), working: side.querySelector(".train-working") };
};
const toastTexts = () => toasts.children.map((toast) => toast.textContent.split(" ").at(-1));  // after the word of its kind
"""
)


@needs_node
def test_a_training_calls_the_routes_of_the_type_asks_before_a_download_and_never_writes_a_label():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/train"] = [409, { code: "weights_consent_required", params: { licence: "apache-2.0", component: "dinov2", variant: "s", bytes: 0 } }];
        const { start } = await panelOf();
        start.click();
        await settle();
        return [requests.map(([method, path]) => `${method} ${path}`), document.querySelector("dialog")?.open === true];
        """,
    )
    paths, asked = shown
    assert "POST /api/projects/p0001/types/classification/train" in paths
    assert not [path for path in paths if "/api/families" in path]  # the page gives the catalogue it read
    assert any(path.startswith("GET /api/jobs") for path in paths)
    assert not [path for path in paths if "/labels" in path.replace("/labels/summary", "")]
    assert asked is True  # the first download asks first


@needs_node
def test_the_train_card_follows_the_next_training_after_one_is_cancelled():
    runs = (
        "[{job: 'j9', kind: 'memory', state: 'queued'}, {job: 'j8', kind: 'finetune', state: 'queued'},"
        " {job: 'j7', kind: 'finetune', state: 'queued'}, {job: 'j6', kind: 'finetune', state: 'done'}]"
    )
    expression = f"[nextTraining({runs}, 'j8'), nextTraining({runs}, 'j7'), nextTraining([], 'j1')]"
    after_eight, after_seven, none = node_json(MODULE, "nextTraining", expression)
    assert after_eight == {"id": "j7"} and after_seven == {"id": "j8"} and none is None


@needs_node
def test_learn_again_in_train_is_primary_and_disabled_with_its_reason_when_no_family_can_be_used():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/models"] = [200, { models: [], current: null, state: { can_learn: true, classes_ready: 2, new_since_last: 0, per_class: { c1: 5, c2: 5 }, min_classes: 2 } }];
        localStorage.setItem("cl.train_chooser_p0001", "1");  // the whole chooser, not the short start
        const memory = await panelOf({ families: [family("cls-memory", "memory")] });
        const learn = memory.actions.querySelector(".learn-button");
        const kids = memory.side.children;
        const order = [".train-learn", ".side-actions"].map((selector) => kids.indexOf(memory.side.querySelector(selector)));
        const none = await panelOf({ families: [] });
        const blocked = none.actions.querySelector(".learn-button");
        return { primary: learn.className.includes("btn-primary"), startHidden: memory.start.hidden, order, blocked: [blocked.disabled, none.actions.textContent.includes("ui.learn.reason.later")] };
        """,
    )
    assert shown["primary"] is True and shown["startHidden"] is True  # a memory family learns at once
    assert shown["order"][0] < shown["order"][1]  # the memory card above the buttons
    assert shown["blocked"] == [True, True]


@needs_node
def test_the_toast_of_a_trained_version_says_where_the_suggestions_come_from():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const ended = async (options, result) => {
          routes["/api/jobs/j1"] = [200, { id: "j1", state: "done", result }];
          toasts.replaceChildren();
          const { panel } = await panelOf(options);
          await panel.adopt({ id: "j1" });
          return toastTexts();
        };
        return [await ended({ current: 2 }, { model: 3 }), await ended({}, { model: 3 }),
          await ended({ type: "detection", unit: "boxes" }, { model: 3, levels: { likely: 0, uncertain: 0 } }),
          await ended({ type: "detection", unit: "boxes" }, { model: 3, levels: { likely: 2, uncertain: 0 } })];
        """,
    )
    assert shown == [
        ["ui.models.train.done_pinned"],  # a version made current earlier keeps the suggestions
        ["ui.models.train.done"],
        ["ui.models.train.done_no_boxes"],  # no box suggested: draw them
        ["ui.models.train.done"],
    ]


def test_the_toasts_of_a_trained_version_have_their_words():
    # the text files: no runtime equivalent in Node
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{current}" in words["ui.models.train.done_pinned"]
        assert "{current}" not in words["ui.models.train.done"]
        assert "{model}" in words["ui.models.train.done_no_boxes"]


@needs_node
def test_every_not_measured_dead_end_of_train_and_versions_links_to_the_keep_to_measure_dialog():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        localStorage.setItem("cl.project", "p0001");
        const { side } = await panelOf();
        const { measureTiles } = await import(new URL("./version-card.js", """
        + json.dumps(STATIC_DIR.joinpath("js", "components", "train-panel.js").as_uri())
        + """).href);
        const tiles = measureTiles({ type: "classification", measure: { status: "none", n: 0 } });
        const link = (root) => { const found = root.querySelector(".reserve-link"); return found && [found.getAttribute("href"), found.textContent]; };
        return [link(side), link(tiles)];
        """,
    )
    assert shown == [["#/p/p0001/data?reserve=1", "ui.models.boxrun.reserve"]] * 2


def test_the_keep_to_measure_dialog_is_opened_from_evaluate_and_data():
    # Evaluate, the Data page and the template: whole screens that do not run in Node (the dialog runs in its own tests)
    for parts in (("components", "evaluate-measure.js"), ("pages", "evaluate.js")):
        assert "reserve-link.js" in read_static("js", *parts), parts
    library = read_data_page()
    assert 'takeFlag("reserve", "1")' in library and "startReserveShare" in library
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="selection-reserve"' in page
    for language in ("en", "pt"):
        for key in ("ui.reference.reserve.button", "ui.reference.reserve.confirm", "error.not_reservable"):
            assert key in texts(language)


@needs_node
def test_train_waits_for_examples():
    """No weights question without examples: Train is disabled and says why."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { start } = await panelOf({ per_class: { c1: 0, c2: 0 } });
        return [start.hidden, start.disabled, start.title];
        """,
    )
    assert shown == [False, True, "ui.models.train.no_examples"]


@needs_node
def test_a_derived_family_says_what_it_makes_and_promises_no_charts():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const derived = { ...family("det-derived-regions", "derived", "detection"), operations: { fit: { where: "worker" } } };
        const { panel, start } = await panelOf({ type: "detection", unit: "boxes", families: [derived], derived: { available: true, reason: null, model: 1 } });
        return [start.textContent, panel.element.textContent.includes("ui.models.train.run_empty_derived"), panel.element.textContent.split("ui.models.train.run_empty").length - 1];
        """,
    )
    assert shown[0].endswith("ui.models.train.start_derived_boxes")
    assert shown[1:] == [True, 1]


@needs_node
def test_with_no_run_a_training_promises_charts_and_a_learning_by_example_does_not():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const keys = ["ui.models.train.run_empty_learn", "ui.models.train.run_empty_derived", "ui.models.train.run_empty"];
        const said = async (options) => { const text = (await panelOf(options)).panel.element.textContent; return keys.find((key) => text.includes(key)); };
        const example = { ...family("det-ex", "matching", "detection"), operations: { fit: { where: "worker" } } };
        return [await said({ families: [family("cls-ft", "finetune")] }), await said({ type: "detection", unit: "boxes", families: [example] })];
        """,
    )
    assert shown == ["ui.models.train.run_empty", "ui.models.train.run_empty_learn"]


@needs_node
def test_the_link_to_every_run_is_drawn_only_when_there_is_a_run():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const link = (panel) => panel.element.querySelector(".train-run .btn-link") !== null;
        const none = await panelOf({ families: [family("cls-ft", "finetune")] });
        const some = await panelOf({ families: [family("cls-ft", "finetune")], runs: [{ job: "j1", kind: "finetune", state: "done", family: "other", variant: "s", device: "cpu", epochs: 10, support: { images: 10 }, started: "2026-01-01T00:00:00Z", finished: "2026-01-01T00:01:40Z" }] });
        return [link(none.panel), link(some.panel)];
        """,
    )
    assert shown == [False, True]


@needs_node
def test_a_learning_by_example_that_failed_away_from_train_shows_its_failure_once_with_try_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const failed = { job: "j9", kind: "memory", state: "failed", error: "weights_download_failed", error_params: { component: "DINOv2 with registers" } };
        const { panel } = await panelOf({ families: [family("cls-mem", "memory")], runs: [failed] });
        const card = panel.element.querySelector(".learn-failure");
        return [card.hidden, card.textContent.includes("ui.models.runs.failed"), card.querySelectorAll("button").length];
        """,
    )
    assert shown == [False, True, 2]  # Try again and Close


@needs_node
def test_masks_from_boxes_say_before_learning_which_images_kept_to_measure_count():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const boxsam = { ...family("ins-derived-boxsam", "derived", "segmentation"), operations: { fit: { where: "worker" } } };
        const reference = { total: 36, per_class: { c1: 36 } };
        const line = async (derived) => (await panelOf({ type: "segmentation", unit: "objects", families: [boxsam], derived, reference })).side.textContent;
        return [await line({ model: 2, reference: 36, answered: 12 }), await line({ model: 2, reference: 36, answered: 36 })];
        """,
    )
    assert "ui.models.train.reference_derived" in shown[0]
    assert "ui.models.train.reference_derived" not in shown[1] and "ui.models.train.reference" in shown[1]


@needs_node
def test_a_learning_by_example_that_runs_says_its_step_once_on_its_own_card():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const anomaly = family("ano-efficientad", "memory", "anomaly");
        const running = { job: "j1", kind: "anomaly", family: "ano-efficientad", state: "running", step: "learning", history: [] };
        const { working } = await panelOf({ type: "anomaly", families: [anomaly], runs: [running] });
        return working.hidden;
        """,
    )
    assert shown is True


def test_no_card_shows_what_was_measured_on_this_machine():
    """No time or size measured here; a comparison that cannot run says which versions."""
    assert "durationOf" not in read_static("js", "components", "run-list.js")
    for language in ("en", "pt"):
        assert "m{a}" in texts(language)["error.models_not_comparable"]
        for key in ("ui.models.runs.col_duration", "ui.models.card.took", "ui.models.card.weights"):
            assert key not in texts(language)


@needs_node
def test_the_train_side_gives_the_estimate_of_the_project_and_no_device_choice():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const past = { job: "j1", kind: "finetune", state: "done", family: "cls-ft", variant: "s", device: "cpu", epochs: 10, support: { images: 10 }, started: "2026-01-01T00:00:00Z", finished: "2026-01-01T00:01:40Z" };
        const first = await panelOf();
        const known = await panelOf({ runs: [past] });
        const pace = (built) => { const line = built.side.querySelector("#train-pace"); return [line.hidden, line.textContent]; };
        return [pace(first), pace(known), known.panel.element.querySelectorAll("select").length, known.side.textContent.includes("device")];
        """,
    )
    assert shown == [[True, ""], [False, "ui.models.train.estimate"], 0, False]


@needs_node
def test_detection_training_says_that_only_complete_images_teach():
    """A person who drew a box is never told there are none."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const det = [family("det-ft", "finetune", "detection")];
        const said = async (inProgress) => {
          const { side, start } = await panelOf({ type: "detection", unit: "boxes", families: det, per_class: { c1: 0, c2: 0 }, inProgress });
          return [side.querySelector(".side-block > .muted:not(.side-count)")?.textContent ?? side.querySelector(".side-block").textContent, start.title];
        };
        return [await said(0), await said(2)];
        """,
    )
    none, open_ = shown
    assert none[1] == "ui.models.train.no_boxes" and none[0].endswith("ui.models.train.no_boxes")
    assert open_[1] == "ui.models.train.no_boxes_complete" and open_[0].endswith(
        "ui.models.train.no_boxes_complete"
    )


def test_the_words_of_complete_images_say_what_complete_does():
    # the text files: no runtime equivalent in Node
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.models.train.no_boxes_complete", "ui.models.train.no_objects_complete"):
            assert words[key] and words[key] != words[key.replace("_complete", "")]
        assert "{shown}" in words["ui.models.train.in_progress.other"]
        for count in ("one", "other"):  # the same words for every type of annotation
            assert not {"detection", "detecção"} & set(words[f"ui.models.train.in_progress.{count}"].split())
        assert (
            "Complete" in words["ui.models.train.in_progress.other"]
            or "completa" in words["ui.models.train.in_progress.other"]
        )
        assert words["ui.boxes.footer.not_complete"] != words["ui.boxes.footer.not_complete"].split(":")[0]
        assert "{done}" in words["ui.models.train.working"] and "{total}" in words["ui.models.train.working"]
        assert "{step}" in words["ui.models.run.working_step"]


@needs_node
def test_a_fine_tuning_of_classes_offers_to_stop_and_keep_its_best_epoch_once_an_epoch_was_checked():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const run = (more) => ({ job: "j1", kind: "finetune", family: "cls-ft", variant: "s", state: "running", params: { epochs: 10 }, history: [], ...more });
        const keep = async (families, more) => {
          const { working } = await panelOf({ families, runs: [run(more)] });
          return working.children.find((node) => node.textContent === "ui.models.run.keep_best");
        };
        const checked = { history: [{ epoch: 1 }], epochs: 10 };
        const before = await keep([family("cls-ft", "finetune")], {});
        const boxes = await keep([family("cls-ft", "finetune", "detection")], checked);
        routes["/api/jobs/j1/keep-best"] = [200, { id: "j1", state: "running" }];
        const offered = await keep([family("cls-ft", "finetune")], checked);
        const hidden = [before.hidden, boxes.hidden, offered.hidden];
        offered.click();
        await settle();
        return { hidden, posted: requests.filter(([, path]) => path.includes("keep-best")), after: [offered.disabled, offered.textContent] };
        """,
    )
    assert shown["hidden"] == [True, True, False]
    assert shown["posted"] == [["POST", "/api/jobs/j1/keep-best"]]
    assert shown["after"] == [True, "ui.models.run.stopping"]


@needs_node
def test_a_running_training_says_the_time_left_why_it_runs_more_epochs_and_how_to_end_sooner():
    shown = dom_run(
        MODULE,
        """
        const started = "2026-01-01T10:00:00Z";
        const now = Date.parse(started) + 120000;  // two epochs in two minutes
        const run = (epochs, asked) => ({ started, epochs, params: { epochs: asked }, history: [{ epoch: 1 }, { epoch: 2 }] });
        return {
          extended: mod.workingWords(run(10, 4), now, false),
          plain: mod.workingWords(run(10, 10), now, false),
          keep: mod.workingWords(run(10, 10), now, true).hint,
          first: mod.workingWords({ started, params: { epochs: 10 }, history: [] }, now, true),
          tuning: mod.workingWords({ started, step: "finding", history: [] }, now, false, { approach: "finetune" }),
          last: mod.workingWords(run(2, 2), now, true),
        };
        """,
    )
    assert shown["extended"] == {
        "status": "ui.models.train.working ui.models.train.working_asked ui.models.train.working_left",
        "hint": "ui.models.train.sooner_size",
    }
    assert (
        shown["plain"]["hint"] == "ui.models.train.sooner" and "working_asked" not in shown["plain"]["status"]
    )
    assert shown["keep"] == "ui.models.train.sooner_keep"
    assert shown["first"] == shown["tuning"] == {"status": "ui.models.run.preparing", "hint": ""}
    assert shown["last"] == {"status": "ui.models.run.finishing", "hint": ""}
    # the epoch being run (the one after those in the history), as the CLI and Runs count it
    assert "done: history.length + 1, total })" in read_static("js", "components", "train-panel.js")


@needs_node
def test_the_train_screen_shows_progress_and_cancel_beside_the_button_and_says_what_a_cancel_kept():
    """Fine-tuning shows its state next to Train, and a cancelled run says nothing was lost."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const run = (more) => ({ job: "j1", kind: "finetune", family: "cls-ft", variant: "s", state: "running", params: { epochs: 10 }, history: [], ...more });
        const working = async (more, families) => {
          const { actions, working, start } = await panelOf({ runs: [run(more)], families });
          return [working.hidden, actions.children.indexOf(working) < actions.children.indexOf(start), working.textContent];
        };
        const epochs = await working({ history: [{ epoch: 1 }, { epoch: 2 }], epochs: 10 });
        const byExample = { ...family("det-match", "matching", "detection"), operations: { fit: { where: "worker" } } };
        const step = await working({ family: "det-match", step: "features" }, [family("cls-ft", "finetune"), byExample]);
        const preparing = await working({});
        const runs = [run({ state: "cancelled", started: true })];
        routes["/api/jobs/j1"] = [200, { id: "j1", state: "cancelled", started: true, resumable: true }];
        const built = await panelOf({ runs });
        await built.panel.adopt({ id: "j1" });
        return { epochs, step, preparing, cancelled: built.panel.element.querySelector(".train-run [role=status]")?.textContent, toast: toastTexts().at(-1) };
        """,
    )
    assert shown["epochs"] == [
        False,
        True,
        "ui.models.train.workingui.models.train.sooner_keepui.models.run.pauseui.models.run.keep_best",
    ]
    assert shown["step"][2].startswith("ui.models.run.working_step")  # a run by example names its step
    assert shown["preparing"][2].startswith("ui.models.run.preparing")
    assert (
        shown["cancelled"] == "ui.models.runs.cancelled_note" and shown["toast"] == "ui.models.train.paused"
    )


@needs_node
def test_cancel_of_a_training_started_elsewhere_ends_with_its_toast():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/api/jobs/j1/cancel"] = [200, { id: "j1", state: "running", cancel_requested: true }];
        routes["/api/jobs/j1"] = [200, { id: "j1", state: "cancelled", started: true }];
        const runs = [{ job: "j1", kind: "finetune", family: "cls-ft", variant: "s", state: "running", params: { epochs: 10 }, history: [] }];
        const { working } = await panelOf({ runs });
        working.querySelector("button").click();
        await settle();
        return [requests.some(([method, path]) => method === "POST" && path.endsWith("/api/jobs/j1/cancel")), toastTexts()];
        """,
    )
    assert shown == [True, ["ui.models.train.cancelled"]]


@needs_node
def test_the_learn_button_comes_first_and_the_chooser_opens_from_choose_another_network():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { panel, side, actions } = await panelOf();
        const layout = panel.element.querySelector(".train-layout");
        const brief = side.querySelector(".train-brief");
        const at = (node) => side.children.indexOf(node);
        const first = [layout.classList.contains("is-brief"), brief.hidden, at(actions) === at(brief) + 1, brief.querySelector(".train-brief-text").textContent];
        brief.querySelector(".train-brief-other").click();
        return { first, chooser: [layout.classList.contains("is-brief"), brief.hidden, side.lastElementChild === actions, localStorage.getItem("cl.train_chooser_p0001")] };
        """,
    )
    assert shown["first"] == [True, False, True, "ui.models.train.brief.recommended"]
    assert shown["chooser"] == [False, True, True, "1"]


@needs_node
def test_a_running_job_keeps_the_chooser_instead_of_the_short_start():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const running = [{ job: "j1", state: "running", kind: "finetune", family: "cls-ft", history: [] }];
        const { panel } = await panelOf({ runs: running });
        const layout = panel.element.querySelector(".train-layout");
        return [layout.classList.contains("is-brief"), panel.element.querySelector(".train-brief").hidden];
        """,
    )
    assert shown == [False, True]


@needs_node
def test_a_training_started_from_the_short_start_keeps_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/train"] = [200, { id: "j1", state: "queued" }];
        routes["/api/jobs/j1"] = [200, { id: "j1", state: "done", result: { model: 1 } }];
        const runs = [];
        const { panel, start } = await panelOf({ runs });
        const layout = panel.element.querySelector(".train-layout");
        const before = layout.classList.contains("is-brief");
        start.click();
        await settle();
        runs.push({ job: "j1", state: "running", kind: "finetune", family: "cls-ft", history: [] });
        panel.repaint();
        return [before, layout.classList.contains("is-brief")];
        """,
    )
    assert shown == [True, True]


@needs_node
def test_the_classes_with_examples_but_nothing_kept_to_measure_are_named():
    classes = "[{id: 'c1', name: 'person'}, {id: 'c2', name: 'car'}, {id: 'c3', name: 'bus'}]"
    expression = f"classesNotKept({classes}, {{c1: 30, c2: 12}}, {{c1: 31, c2: 0, c3: 0}})"
    assert node_json(MODULE, "classesNotKept", expression) == ["car"]
    for language in ("en", "pt"):
        assert "{classes}" in texts(language)["ui.models.train.reference_missing"]


@needs_node
def test_a_family_that_learns_by_example_says_learn_and_a_fine_tuning_says_train():
    expression = "[learnWords({approach: 'finetune'}), learnWords({approach: 'matching'}), learnWords(null)]"
    tuned, matched, unknown = node_json(MODULE, "learnWords", expression)
    assert tuned == {"title": "ui.models.train.run_title", "consent": "ui.models.train.consent_accept"}
    assert (
        matched
        == unknown
        == {"title": "ui.models.train.run_title_learn", "consent": "ui.learn.consent.accept"}
    )


@needs_node
def test_train_of_a_project_without_images_points_to_data_and_offers_no_reserve():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        localStorage.setItem("cl.project", "p0001");
        const text = async (images) => {
          const { side } = await panelOf({ per_class: { c1: 0, c2: 0 }, images });
          return [side.textContent, side.querySelector("a.btn-link")?.getAttribute("href") ?? null];
        };
        return [await text(0), await text(5)];
        """,
    )
    empty, some = shown
    assert "ui.models.train.no_images" in empty[0] and "ui.models.train.go_import" in empty[0]
    assert "ui.models.boxrun.reserve" not in empty[0] and empty[1].endswith("/data")
    assert "ui.models.train.no_images" not in some[0] and "ui.models.boxrun.reserve" in some[0]


@needs_node
def test_train_of_a_project_without_images_shows_the_empty_state_of_the_other_tabs():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        localStorage.setItem("cl.project", "p0001");
        const state = async (images) => {
          const { panel } = await panelOf({ per_class: { c1: 0, c2: 0 }, images });
          const empty = panel.element.querySelector(".empty");
          const layout = panel.element.querySelector(".train-layout");
          const run = panel.element.querySelector(".train-run");
          return [empty.hidden, layout.hidden, run.hidden, empty.textContent, empty.querySelector("a.btn-primary").getAttribute("href")];
        };
        return [await state(0), await state(5)];
        """,
    )
    empty, some = shown
    assert empty[:3] == [False, True, True] and empty[4].endswith("/data")
    assert "ui.label.no_images_title" in empty[3] and "ui.models.train.go_import" in empty[3]
    assert some[:3] == [True, False, False]


@needs_node
def test_once_a_version_exists_a_fine_tuning_says_what_learning_again_does_and_learn_again():
    """As the card of the memory families and the learn button of Data: the examples only before the first version."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const again = (side) => [...side.querySelectorAll("p")].find((p) => p.textContent.startsWith("ui.learn.again"));
        const read = ({ start, side }) => [start.textContent, again(side)?.textContent ?? null];
        const last = ({ side }) => again(side) === again(side).parentElement.lastElementChild;  // after the classes
        return [read(await panelOf()), read(await panelOf({ latest: 3 })), read(await panelOf({ latest: 3, fresh: 2, current: 1 })), last(await panelOf({ latest: 3 })), read(await panelOf({ latest: 3, current: 3 })), read(await panelOf({ latest: 3, suggesting: null }))];
        """,
    )
    assert shown[0][0].endswith("ui.models.train.start") and shown[0][1] is None
    assert shown[3] is True
    assert shown[1] == [shown[1][0], "ui.learn.again.none ui.learn.again.replaces"]
    assert shown[1][0].endswith("ui.learn.button_again")
    assert shown[2][1] == "ui.learn.again.text ui.learn.again.keeps"
    assert shown[2][0].endswith("ui.learn.button_again_new")
    assert shown[4][1] == "ui.learn.again.none ui.learn.again.keeps"  # the newest is current: it keeps them
    assert shown[5][1] == "ui.learn.again.none ui.learn.again.creates"  # no suggestions: nothing to replace


@needs_node
def test_the_examples_of_a_type_of_images_are_the_images_not_the_classes_they_carry():
    """A multi-label image with two classes is one example: the count follows the images (support)."""
    disabled = dom_run(
        MODULE,
        SETUP
        + """
        const { start } = await panelOf({ unit: "images", per_class: { c1: 0, c2: 0 }, support: 4 });
        const boxes = await panelOf({ type: "detection", unit: "boxes", families: [family("det-ft", "finetune", "detection")], per_class: { c1: 0, c2: 0 } });
        return [start.disabled, boxes.start.disabled];
        """,
    )
    assert disabled == [False, True]


@needs_node
def test_only_a_type_of_objects_has_the_boxes_learn_again_row_in_the_side_card():
    rows = dom_run(
        MODULE,
        SETUP
        + """
        const classification = await panelOf();
        const detection = await panelOf({ type: "detection" });
        return [classification.side.querySelectorAll(".auto-row").length, detection.side.querySelectorAll(".auto-row").length];
        """,
    )
    assert rows[0] == 0 and rows[1] >= 1  # the classification card has no row of the boxes


@needs_node
def test_a_fine_tuning_of_boxes_names_the_classes_below_its_minimum_it_will_not_train():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const det = { ...family("det-ft", "finetune", "detection"), needs: { min_per_class: 30 } };
        const said = async (per_class) => {
          const { side } = await panelOf({ type: "detection", unit: "boxes", families: [det], per_class });
          const line = [...side.querySelectorAll("p")].find((item) => item.textContent === "ui.models.train.below_minimum");
          return line ? !line.hidden : false;
        };
        return [await said({ c1: 40, c2: 5 }), await said({ c1: 40, c2: 30 })];
        """,
    )
    assert shown == [True, False]


@needs_node
def test_a_paused_training_is_resumed_from_train_with_start_over_beside_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const job = (state, resumable) => ({ id: "j1", kind: "ml_train", state, resumable, params: { type: "classification", family: "cls-ft", variant: "s" } });
        const listed = (ended) => { routes["state=queued"] = [200, { jobs: [] }]; routes["state=done"] = [200, { jobs: ended }]; };
        const words = (built) => [built.start.textContent, built.start.hidden, built.side.querySelector("#train-restart").hidden];
        listed([job("cancelled", true)]);
        routes["/api/jobs/j1/resume"] = [200, { id: "j1", state: "queued" }];
        routes["/api/jobs/j1"] = [200, { id: "j1", state: "running" }];
        const paused = await panelOf();
        const offered = words(paused);
        paused.start.click();
        await settle();
        listed([job("cancelled", false)]);
        const stopped = await panelOf();
        return { offered, resumed: requests.some(([method, path]) => method === "POST" && path.endsWith("/api/jobs/j1/resume")), stopped: words(stopped) };
        """,
    )
    assert shown["offered"] == ["ui.learn.resume", False, False]
    assert shown["resumed"] is True
    assert (
        shown["stopped"][2] is True and shown["stopped"][0] != "ui.learn.resume"
    )  # nothing to resume: one button
