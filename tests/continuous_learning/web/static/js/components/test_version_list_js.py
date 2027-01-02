# ruff: noqa: E501 (lines of JavaScript)

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "version-list.js")

# the server answers the notes and the rounds; every other reading is refused, the tab draws without it
SETUP = """
Object.defineProperty(Element.prototype, "options", { get() { return this.querySelectorAll("option"); } });
const asked = [];
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  asked.push(path);
  const body = path.includes("version-history") ? { notes: {} } : path.includes("/rounds") ? { rounds: [] } : null;
  return { ok: body !== null, status: body ? 200 : 404, headers: new Headers(), json: async () => body ?? { code: "not_found" } };
};
const versions = async (type, current = 2, extra = {}) => {
  const models = [1, 2].map((number) => ({ number, family: "f", type, approach: "memory", created: "2026-01-0" + number, ...(type === "segmentation" ? { output: "region_probs" } : {}), ...extra }));
  const ctx = { project: { id: "p1", type, classes: [] }, base: `/api/projects/p1/types/${type}`, families: [], info: () => ({ models }), current: () => current, openTrain() {}, openRun() {}, reload() {} };
  const list = mod.createVersionList(ctx);
  document.body.replaceChildren(list.element);
  await tick();
  return Object.assign(list.element, { list });
};
"""


@needs_node
def test_compare_is_offered_for_segmentation_versions_too():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tab = await versions("segmentation");
        const compare = [...tab.querySelectorAll(".run-card .card-actions button")].find((button) => button.textContent.includes("ui.models.compare.with"));
        return [tab.querySelectorAll(".compare-section").length, compare.disabled];
        """,
    )
    assert shown == [1, False]


@needs_node
def test_the_examples_of_a_version_are_counted_in_images_like_the_runs_do():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const cells = [];
        for (const type of ["classification", "detection"]) {
          const tab = await versions(type);
          cells.push([...tab.querySelectorAll("thead th")].map((th) => th.textContent)[2], tab.querySelector("tbody td.num").textContent);
        }
        return cells;
        """,
    )
    assert shown == ["ui.models.versions.col_examples", "ui.models.runs.images"] * 2


@needs_node
def test_versions_have_one_make_current_and_one_visible_delete_on_the_card_and_no_menu():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tab = await versions("classification", 1);
        tab.list.open(2);
        const named = (root, text) => [...root.querySelectorAll("button")].filter((button) => button.textContent.includes(text)).map((button) => button.getAttribute("role") ?? button.className);
        const card = tab.querySelector(".run-card");
        return { rows: named(tab.querySelector(".versions-table"), "ui.models.versions.make_current"), card: named(card, "ui.models.versions.make_current"),
          remove: named(tab, "ui.models.delete.button"), menus: tab.querySelectorAll(".menu").length, line: tab.querySelector(".versions-line").hidden };
        """,
    )
    assert shown["rows"] == []  # a row opens its card, where the actions are: none is offered twice
    assert shown["card"] == ["btn btn-primary"]
    assert shown["remove"] == ["btn btn-secondary btn-danger-outline"] and shown["menus"] == 0
    assert shown["line"] is False


@needs_node
def test_only_classification_asks_for_the_report_of_dont_know_images():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const read = [];
        for (const type of ["classification", "detection", "segmentation", "anomaly"]) {
          asked.length = 0;
          await versions(type);
          read.push(asked.some((path) => path.endsWith("/unknown")));
        }
        return read;
        """,
    )
    assert shown == [True, False, False, False]


@needs_node
def test_the_header_of_the_measure_of_several_classes_per_image_names_its_plain_micro_f1():
    heads = dom_run(
        MODULE,
        SETUP
        + """
        const head = async (extra) => [...(await versions("classification", 2, extra)).querySelectorAll("thead th")].map((cell) => [cell.textContent, cell.getAttribute("title")]).find(([text]) => text.includes("col_measure") || text.includes("col_reference"));
        return [await head({}), await head({ measure: { status: "measured", multi_label: true, micro_f1: 0.9, n: 9 } })];
        """,
    )
    # the macro-F1 head explains its metric; the plain micro-F1 one does not take that help
    assert heads == [
        ["ui.models.runs.col_measure", "ui.models.macro_help"],
        ["ui.models.versions.col_reference_multi", None],
    ]


@needs_node
def test_a_measure_cell_leaves_out_the_metric_its_header_names():
    cells = dom_run(
        MODULE,
        SETUP
        + """
        const range = { value: 0.9, low: 0.8, high: 1 };
        const measure = { status: "measured", n: 9, macro_f1: range, accuracy: range, balanced_accuracy: range, classes: [] };
        const table = await versions("classification", 2, { measure });
        return [...table.querySelectorAll("tbody tr")].map((row) => row.children[4].textContent);
        """,
    )
    assert cells == ["ui.models.versions.measured_bare", "ui.models.versions.measured_bare"]


@needs_node
def test_the_versions_line_points_to_evaluate_when_another_version_measures_clearly_better():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const measured = (number, value, low, high) => ({ number, family: "f", type: "classification", approach: "memory",
          created: "2026-01-01", measure: { status: "measured", primary: "macro_f1", n: 36, macro_f1: { value, low, high }, accuracy: { value, low, high },
            balanced_accuracy: { value, low, high } } });
        const ctx = { project: { id: "p1", type: "classification", classes: [] }, base: "/api/projects/p1/types/classification",
          families: [], info: () => ({ models: [measured(1, 0.9, 0.8, 1), measured(2, 0.3, 0.2, 0.4)] }), current: () => 2,
          openTrain() {}, openRun() {}, reload() {} };
        const list = mod.createVersionList(ctx);
        document.body.replaceChildren(list.element);
        await tick();
        const line = [...list.element.querySelectorAll(".versions-line")].find((item) => item.querySelector("a"));
        return { text: line.textContent, link: line?.querySelector("a")?.getAttribute("href") };
        """,
    )
    assert "ui.models.better" in (shown["text"] or "") and shown["link"] == "#/p/p1/evaluate"
