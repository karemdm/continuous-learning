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
