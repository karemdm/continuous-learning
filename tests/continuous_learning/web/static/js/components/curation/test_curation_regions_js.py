import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "curation", "curation-regions.js")

SETUP = """
const opened = [];
const shown = [];
const region = (id, over = {}) => ({
  id, name: `Region ${id}`, color: "#112233", count: 3, fresh: true, ids: ["a", "b"], ...over,
});
const buttonsOf = (element) => element.querySelector(".cur-draft")
  .querySelectorAll("button").map((b) => b.textContent);
const panel = (regions, over = {}) => {
  const s = {
    regions,
    draftIds: [],
    map: { m: { draft: null, editing: null, chosenRegions: new Set(), ...over } },
  };
  const hooks = {
    done: () => {},
    repaint: () => {},
    open: (group) => opened.push(group),
    show: (ids, source) => shown.push([ids, source]),
  };
  const made = mod.createRegionsPanel(s, hooks);
  made.paint();
  return { s, element: made.element };
};
"""


@needs_node
def test_the_regions_panel_draws_no_empty_part_and_says_so_when_there_is_no_region():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const { element } = panel([]);
        return {
          text: element.textContent,
          kids: element.childNodes.length,
          texts: element.children.map((child) => child.textContent),
        };
        """,
    )
    assert "null" not in found["text"] and "undefined" not in found["text"]
    assert found["texts"][0] == "ui.curation.region.title"
    assert found["texts"][-1] == "ui.curation.region.none"
    assert found["kids"] == 4


@needs_node
def test_the_name_of_the_panel_follows_the_language():
    title = "ui.curation.region.title"
    books = {lang: {title: texts(lang)[title]} for lang in ("en", "pt")}
    found = dom_run(
        MODULE,
        SETUP
        + "const books = "
        + json.dumps(books)
        + """;
        globalThis.fetch = async (url) => ({ ok: true, status: 200,
          json: async () => books[String(url).includes("pt") ? "pt" : "en"] });
        const i18n = await import("""
        + json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
        + """);
        await i18n.setLanguage("pt", false);
        const m = { draft: null, editing: null, chosenRegions: new Set() };
        const s = { regions: [], draftIds: [], map: { m } };
        const made = mod.createRegionsPanel(s, {});
        made.paint();
        const before = made.element.getAttribute("aria-label");
        await i18n.setLanguage("en", false);
        made.paint();  // what the tab does on a change of language
        return [before, made.element.getAttribute("aria-label")];
        """,
    )
    assert found == [texts("pt")["ui.curation.region.title"], texts("en")["ui.curation.region.title"]]


@needs_node
def test_a_region_row_shows_its_count_and_a_tick_shows_its_images_and_enter_opens_it():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const { element, s } = panel([region(1), region(2, { fresh: false, excluded: ["x"] })]);
        const rows = element.querySelectorAll(".cur-region");
        const box = rows[0].querySelector('input[type="checkbox"]');
        box.checked = true;
        box.dispatchEvent(new Event("change", { bubbles: true }));
        const press = new Event("keydown", { bubbles: true, cancelable: true });
        press.key = "Enter";
        box.dispatchEvent(press);
        return {
          rows: rows.length,
          counts: rows.map((row) => row.querySelector(".cur-region-count").textContent),
          older: rows.map((row) => row.querySelectorAll(".cur-region-old").length),
          shown,
          opened,
          chosen: [...s.map.m.chosenRegions],
          prevented: press.defaultPrevented,
        };
        """,
    )
    assert found["rows"] == 2
    assert found["older"] == [0, 1]
    assert found["counts"][0] == "ui.curation.region.count"
    assert found["counts"][1].endswith(", ui.curation.region.excluded_n")
    assert found["shown"] == [[["a", "b"], "Region 1"]] and found["chosen"] == [1]
    assert found["opened"] == [{"kind": "region", "id": 1}] and found["prevented"] is True


@needs_node
def test_the_panel_offers_to_save_a_drawn_region_and_to_apply_or_cancel_an_edit():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const draft = panel([], { draft: [[0, 0]] });
        const idle = draft.element.querySelectorAll(".cur-draft").length;
        draft.s.draftIds = ["a", "b"];
        const hooks = { done() {}, repaint() {}, open() {}, show() {} };
        const again = mod.createRegionsPanel(draft.s, hooks);
        again.paint();
        const editing = panel([region(5)], { editing: { regionId: 5 } });
        return {
          idle,
          drawing: buttonsOf(again.element),
          editing: buttonsOf(editing.element),
        };
        """,
    )
    assert found["idle"] == 0
    assert found["drawing"] == ["ui.curation.region.save", "ui.curation.region.discard"]
    assert found["editing"] == ["ui.curation.region.apply", "ui.curation.region.cancel"]


def test_the_curation_tab_is_translated_in_pt():
    words = json.loads((STATIC_DIR.parent.parent / "i18n" / "pt.json").read_text(encoding="utf-8"))
    assert words["ui.curation.tab"] == "Curadoria" and "Curation" not in words["ui.curation.overview_open"]
