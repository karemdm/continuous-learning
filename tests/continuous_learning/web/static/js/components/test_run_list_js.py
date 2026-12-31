# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "run-list.js")


@needs_node
def test_the_keys_move_the_selection_and_show_more_merges_the_pages_once():
    expression = (
        "[moveSelection(3, 0, 'ArrowDown'), moveSelection(3, 0, 'ArrowUp'), moveSelection(3, 1, 'End'),"
        " moveSelection(0, 0, 'Home'), mergeRuns([{job: 'j2'}, {job: 'j1'}], [{job: 'j1'}, {job: 'j0'}]).map((run) => run.job)]"  # noqa: E501 (JavaScript)
    )
    down, up, end, none, merged = node_json(
        ("components", "run-list.js"), "moveSelection, mergeRuns", expression
    )
    assert (down, up, end, none) == (1, 0, 2, None)
    assert merged == ["j2", "j1", "j0"]


@needs_node
def test_a_queued_learning_keeps_the_feed_reading():
    going = node_json(
        ("components", "runs-feed.js"),
        "isGoing",
        "['queued', 'running', 'done', 'cancelled'].map((state) => isGoing({state}))",
    )
    assert going == [True, True, False, False]


HARNESS = """
Object.defineProperty(Element.prototype, "options", { get() { return this.querySelectorAll("option"); } });
globalThis.location = { hash: "" };
globalThis.addEventListener = () => {};
const requests = [];
globalThis.fetch = async (url, init = {}) => {
  requests.push([init.method ?? "GET", String(url)]);
  return { ok: true, status: 200, headers: new Headers(), json: async () => ({}) };
};
const family = { id: "cls-ft", approach: "finetune", name: { en: "Fine" }, variants: [{ id: "s", label: "Small", component_variant: "dinov2:vits14" }], produces: [], params: { properties: {} } };
const run = (job, extra = {}) => ({ job, seq: 1, state: "done", kind: "finetune", family: "cls-ft", variant: "s", type: "classification", model: null, started: 1700000000, finished: 1700000100, history: [], params: {}, ...extra });
const tab = async (runs, { cards = [], families = [family] } = {}) => {
  const feed = { runs: () => runs, subscribe: (fn) => fn(), total: () => runs.length, error: () => null, refresh: async () => {} };
  const ctx = { base: "/api/projects/p1/types/classification", project: { id: "p1", classes: [] }, families, feed,
    info: () => ({ models: cards }), openVersion() {}, hasVersion: () => true, openTrain() {}, openRuns() {}, signal: new AbortController().signal };
  const list = mod.createRunList(ctx);
  document.body.append(list.element);
  list.repaint();
  await tick();
  return list.element;
};
const headers = (element) => element.querySelectorAll("th").map((cell) => cell.textContent);
"""


@needs_node
def test_the_runs_table_has_the_start_as_a_day_and_hides_the_measure_until_a_run_has_one():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const plain = await tab([run("j1")]);
        const measured = run("j2", { model: 2, measure: { status: "measured", n: { images: 4 }, macro_f1: { value: 0.5, low: 0.4, high: 0.6 } } });
        const withMeasure = await tab([measured, run("j1")]);
        return [headers(plain), headers(withMeasure)];
        """,
    )
    plain, with_measure = shown
    assert len(plain) == 6 and "ui.models.runs.col_measure" not in plain
    assert len(with_measure) == 7 and "ui.models.runs.col_measure" in with_measure
    assert not any("duration" in name or "origin" in name for name in plain + with_measure)


@needs_node
def test_the_empty_state_waits_for_the_first_reading_of_the_runs():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        let answer = null;
        let runs = [];
        const feed = { runs: () => runs, subscribe: (fn) => { answer = fn; }, total: () => runs.length, error: () => null, refresh: async () => {} };
        const ctx = { base: "/api/projects/p1/types/classification", project: { id: "p1", classes: [] }, families: [family], feed,
          info: () => ({ models: [] }), openVersion() {}, hasVersion: () => true, openTrain() {}, openRuns() {}, signal: new AbortController().signal };
        const list = mod.createRunList(ctx);
        document.body.append(list.element);
        const empty = () => list.element.querySelector(".empty");
        await tick();
        const loading = [empty().hidden, list.element.querySelector(".run-history-skeleton") !== null];
        runs = [run("j1")];
        answer(runs);
        await tick();
        const withRuns = empty().hidden;
        runs = [];
        answer(runs);
        await tick();
        return [loading, withRuns, empty().hidden];
        """,
    )
    assert shown == [[True, True], True, False]


@needs_node
def test_the_phone_card_names_the_family_and_size_and_a_queued_run_can_be_removed():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const element = await tab([run("j2", { state: "queued", queued: 1700000200 }), run("j1")]);
        const phone = element.querySelectorAll(".run-history-card").map((card) => card.textContent);
        const card = element.querySelector(".run-history-detail .run-card");
        const remove = card.querySelector(".card-actions button");
        remove.click();
        await tick();
        return { phone, note: card.textContent.includes("ui.models.runs.queued_note"), remove: remove.textContent, requests };
        """,
    )
    assert all("Fine · Small" in text for text in shown["phone"])
    assert shown["note"] is True and shown["remove"] == "ui.models.run.remove_queue"
    assert ["POST", "/api/jobs/j2/cancel"] in shown["requests"]


@needs_node
def test_a_running_run_whose_cancel_was_asked_says_pausing_from_the_list():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const element = await tab([run("j2", { state: "running", cancel_requested: true })]);
        const button = element.querySelector(".run-history-detail .run-card .card-actions button");
        return { text: button.textContent, disabled: button.disabled };
        """,
    )
    assert shown == {"text": "ui.models.run.pausing", "disabled": True}


@needs_node
def test_the_card_of_a_run_that_ended_says_how_long_it_ran():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const times = { started: "2026-01-01T10:00:00+00:00", finished: "2026-01-01T10:12:00+00:00" };
        const facts = async (extra) => (await tab([run("j1", extra)])).querySelector(".run-history-detail .facts").textContent;
        return [await facts(times), await facts({ ...times, state: "running" })];
        """,
    )
    assert "ui.models.run.duration12 min" in shown[0]
    assert "ui.models.run.duration" not in shown[1]


@needs_node
def test_a_run_that_made_no_version_shows_no_measure_tile():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const tiles = async (extra) => (await tab([run("j1", extra)])).querySelectorAll(".run-history-detail .metric").length;
        return [await tiles({}), await tiles({ state: "cancelled" }), await tiles({ state: "failed", error: "interrupted" })];
        """,
    )
    assert shown == [2, 1, 1]


@needs_node
def test_a_run_that_started_on_its_own_names_the_setting_and_a_manual_run_the_train_tab():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const origin = async (kind) => (await tab([run("j1", { origin: kind })])).querySelector(".run-history-detail .facts dd").textContent;
        return [await origin("auto"), await origin("train")];
        """,
    )
    assert shown == ["ui.learn.auto.title", "ui.models.runs.origin.train"]


@needs_node
def test_a_running_detection_by_example_says_how_many_images_are_done_and_the_time_left_in_its_card():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const going = { state: "running", type: "detection", family: "det-match", step: "finding", progress: { done: 1, total: 13, phase: "predict" }, eta_seconds: 1800 };
        const progress = async (extra) => (await tab([run("j1", { ...going, ...extra })])).querySelector(".run-history-detail .box-run-progress");
        const counted = await progress({});
        const idle = await progress({ progress: null });
        return [counted?.textContent, counted?.getAttribute("role"), idle];
        """,
    )
    assert shown == ["ui.models.boxrun.count · ui.models.run.left", "status", None]


@needs_node
def test_the_name_of_a_run_opens_its_card():
    """Clicking a run name selects it and brings its card into view with the focus on its title."""
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const element = await tab([run("j2", { seq: 2 }), run("j1")]);
        const names = element.querySelectorAll("tbody .run-name");
        names[1].click();
        const title = element.querySelector(".run-history-detail .run-card-title");
        return [names[1].textContent === title.textContent, document.activeElement === title,
          element.querySelectorAll("tbody .run-name").map((name) => name.getAttribute("aria-current"))];
        """,
    )
    assert shown == [True, True, [None, "true"]]


@needs_node
def test_a_click_anywhere_on_a_row_opens_its_card_and_marks_the_row_for_the_eye_only():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const element = await tab([run("j2", { seq: 2 }), run("j1")]);
        element.querySelectorAll("tbody tr")[1].querySelector(".run-col-family").click();
        const rows = element.querySelectorAll("tbody tr");
        return [rows.map((row) => row.className), rows.map((row) => row.getAttribute("aria-selected")),
          element.querySelectorAll("tbody .run-name").map((name) => name.getAttribute("aria-current"))];
        """,
    )
    assert shown == [["", "is-open"], [None, None], [None, "true"]]


@needs_node
def test_a_card_is_named_by_the_number_of_its_run_and_says_a_restart_by_the_state_of_the_run():
    """The card shows no job id; the restart note promises a version only while the run goes on."""
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const note = async (state, progress) => {
          const element = await tab([run("j7", { seq: 4, state, resumed: 1, progress })]);
          return [element.querySelector(".run-card").getAttribute("aria-label"),
            element.querySelector(".run-card .run-restarted").textContent];
        };
        const plain = await tab([run("j8", { seq: 5 })]);
        return [await note("running"), await note("done"), await note("running", { done: 5, total: 9, kept: 4 }),
          plain.querySelectorAll(".run-restarted").length,
          plain.textContent.includes("j8")];
        """,
    )
    assert shown == [
        ["ui.models.runs.name", "ui.models.run.restarted"],
        ["ui.models.runs.name", "ui.models.run.restarted_ended"],
        ["ui.models.runs.name", "ui.models.run.resumed"],  # its step kept what the earlier attempt did
        0,
        False,
    ]


@needs_node
def test_a_run_names_its_network_by_its_label_and_a_manual_run_is_not_called_manual():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const card = { number: 3, extractor: { component: "dinov2", variant: "vits14", size: 224 } };
        const element = await tab([run("j1", { model: 3 })], { cards: [card] });
        return element.querySelector(".run-history-detail .facts").textContent;
        """,
    )
    assert "Small · 224 px" in shown and "dinov2" not in shown
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.models.runs.origin.train"] != "Manual"


def test_the_measure_words_name_the_metric_of_the_type():
    for language in ("en", "pt"):
        assert "ui.models.runs.not_measured_why" in texts(language)
        assert "mAP50" in texts(language)["ui.models.runs.col_measure_map"]
        assert "macro-F1" not in texts(language)["ui.models.runs.measure_note_map"]
        assert "AUROC" in texts(language)["ui.models.runs.measure_note_auroc"]
        assert "macro-F1" not in texts(language)["ui.models.runs.measure_note_auroc"]


@needs_node
def test_a_running_run_pauses_and_a_paused_one_shows_paused_and_resumes_from_its_card():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const actions = async (extra) => (await tab([run("j2", extra)])).querySelector(".run-history-detail .run-card");
        const running = await actions({ state: "running" });
        running.querySelector(".card-actions button").click();
        await tick();
        const paused = await actions({ state: "cancelled", resumable: true });
        const resume = paused.querySelector(".card-actions .btn-primary");
        resume.click();
        await tick();
        const plain = await actions({ state: "cancelled" });
        return {
          pause: running.querySelector(".card-actions button").textContent,
          badge: paused.querySelector(".run-head .badge").textContent,
          resume: resume.textContent,
          plain: [plain.querySelector(".run-head .badge").textContent, plain.querySelector(".card-actions .btn-primary")],
          requests: requests.filter(([method]) => method === "POST"),
        };
        """,
    )
    assert shown["pause"] == "ui.models.run.pause" and shown["badge"] == "ui.models.state.paused"
    assert shown["resume"] == "ui.activity.resume" and shown["plain"] == ["ui.models.state.cancelled", None]
    assert shown["requests"] == [["POST", "/api/jobs/j2/cancel"], ["POST", "/api/jobs/j2/resume"]]


@needs_node
def test_a_running_run_offers_cancel_beside_pause_and_asks_before_it_deletes_the_run():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const element = await tab([run("j2", { state: "running" })]);
        const buttons = element.querySelectorAll(".run-history-detail .run-card .card-actions button");
        const labels = buttons.map((button) => button.textContent);
        buttons[1].click();
        await tick();
        return { labels, asked: document.querySelector("dialog").textContent, sent: requests.filter(([method]) => method !== "GET") };
        """,
    )
    assert shown["labels"] == ["ui.models.run.pause", "ui.models.run.cancel"]
    assert "ui.models.run.cancel_title" in shown["asked"] and shown["sent"] == []
    for language in ("en", "pt"):
        words = texts(language)
        assert words["ui.models.run.cancel"] != words["ui.models.run.pause"] != words["ui.models.run.pausing"]


@needs_node
def test_a_running_anomaly_run_says_why_its_auroc_has_no_value_and_what_it_is():
    shown = dom_run(
        MODULE,
        HARNESS
        + """
        const anomaly = { ...family, id: "ano", approach: "memory", functionality: "anomaly", produces: ["anomaly_maps"] };
        const element = await tab([run("j2", { state: "running", kind: "memory", family: "ano", type: "anomaly" })], { families: [anomaly] });
        const tile = element.querySelector(".run-history-detail .metric");
        return tile.textContent;
        """,
    )
    assert "ui.models.compare.auroc" in shown and "ui.models.run.measure_pending" in shown
    assert "ui.models.run.auroc_gloss" in shown
