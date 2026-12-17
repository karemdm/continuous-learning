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
const versions = async (type, current = 2) => {
  const models = [1, 2].map((number) => ({ number, family: "f", type, approach: "memory", created: "2026-01-0" + number, ...(type === "segmentation" ? { output: "region_probs" } : {}) }));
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
def test_versions_have_one_make_current_per_card_and_delete_in_a_menu_next_to_the_title():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tab = await versions("classification", 1);
        tab.list.open(2);
        const named = (root, text) => [...root.querySelectorAll("button")].filter((button) => button.textContent.includes(text)).map((button) => button.getAttribute("role") ?? button.className);
        const card = tab.querySelector(".run-card");
        return { rows: named(tab.querySelector(".versions-table"), "ui.models.versions.make_current"), card: named(card, "ui.models.versions.make_current"),
          remove: named(card, "ui.models.delete.button"), menuInHead: card.querySelector(".run-head .menu") !== null, line: tab.querySelector(".versions-line").hidden };
        """,
    )
    assert shown["rows"] == ["menuitem"]  # the table offers it in the menu of the row that is not current
    assert shown["card"] == ["btn btn-primary"]
    assert shown["remove"] == ["menuitem"] and shown["menuInHead"] is True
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
