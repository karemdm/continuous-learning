# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "components-available.js")

SETUP = """
globalThis.fetch = async () => ({ status: 200, ok: true, headers: { get: () => null }, json: async () => ({ jobs: [] }) });
const ml = { kind: "managed", python: "3.12.1", extras: [{ id: "ml", families: ["f1"] }, { id: "sam", families: ["f5"] }],
  components: [{ id: "rfdetr", licences: ["Apache-2.0", "BSD-3-Clause"], source: "https://example.org/g" }] };
const families = [
  { id: "f1", name: { en: "Alpha Net" }, functionality: "detection", extra: "ml", status: "installed" },
  { id: "f3", name: { en: "Gamma Net" }, functionality: "detection", extra: "rfdetr", status: "needs_extra",
    can_install: true, missing: ["torch"], licence: { code: "Apache-2.0", source: "https://example.org/g" } },
  { id: "f4", name: { en: "Delta Net" }, functionality: "detection", extra: "dfine", status: "not_available" },
  { id: "f5", name: { en: "Echo Net" }, functionality: "detection", extra: "sam", status: "needs_extra" },
];
"""


@needs_node
def test_only_a_component_no_installed_family_covers_and_that_can_be_installed_is_available():
    found = dom_run(
        MODULE,
        SETUP
        + """
        return mod.availableComponents(ml, families).map((item) => [item.extra, item.missing.id]);
        """,
    )
    assert found == [["rfdetr", "f3"]]  # dfine is not available here, sam is covered by an installed extra


@needs_node
def test_an_available_component_shows_its_license_and_source_and_an_install_button():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const block = mod.availableBlock(ml, families, { nameOf: (extra) => `name ${extra}`, reload: () => {}, signal: new AbortController().signal });
        const row = block.querySelector(".storage-row");
        return { blocks: block.dataset.storageBlock, lines: [...row.querySelectorAll(".storage-name > span")].map((s) => s.textContent),
          source: row.querySelector("a").getAttribute("href"), licence: row.querySelector("[data-component-licence]").firstChild.textContent,
          label: row.querySelector(".install-box button").getAttribute("aria-label"), buttons: [...row.querySelectorAll("button")].filter((b) => !b.hidden).length,
          none: mod.availableBlock({ ...ml, extras: [...ml.extras, { id: "rfdetr", families: [] }] }, families, {}) };
        """,
    )
    assert found["blocks"] == "available" and found["lines"][0] == "name rfdetr"
    assert found["source"] == "https://example.org/g" and found["buttons"] == 1
    assert (found["licence"], found["label"]) == ("ui.components.licence", "ui.components.install_aria")
    assert found["none"] is None  # every component installed: no block at all


@needs_node
def test_used_by_leaves_out_the_families_that_cannot_run_here():
    found = dom_run(MODULE, SETUP + "return mod.runnable(families).map((family) => family.id);")
    assert found == ["f1", "f3", "f5"]


@needs_node
def test_available_rows_are_sorted_by_the_name_a_person_sees_and_laid_out_as_component_rows():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const more = [...families, { id: "f6", name: { en: "Foxtrot" }, functionality: "detection", extra: "owl", status: "needs_extra", can_install: true, missing: ["x"] }];
        const names = { rfdetr: "Zulu", owl: "Alpha" };
        const block = mod.availableBlock(ml, more, { nameOf: (extra) => names[extra], reload: () => {}, signal: new AbortController().signal });
        const rows = [...block.querySelectorAll(".storage-row")];
        return { order: rows.map((row) => row.dataset.extra), layout: rows.every((row) => row.classList.contains("component-row")),
          bold: rows.map((row) => row.querySelector(".component-name").textContent) };
        """,
    )
    assert found["order"] == ["owl", "rfdetr"] and found["layout"]
    assert found["bold"] == ["Alpha", "Zulu"]


@needs_node
def test_a_component_also_names_the_functions_of_the_app_that_call_it_directly():
    found = dom_run(
        MODULE,
        SETUP
        + """
        return [mod.usedByNames("owl", families.slice(0, 1)), mod.usedByNames("sam", families.slice(0, 1))];
        """,
    )
    assert found == [["Alpha Net", "ui.components.feature.text_prompt"], ["Alpha Net"]]
