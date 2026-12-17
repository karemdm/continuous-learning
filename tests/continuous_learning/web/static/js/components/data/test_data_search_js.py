from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "data", "data-search.js")
COMPONENTS = STATIC_DIR.joinpath("js", "components").as_uri()

PAGE = """
const { createTextSearch } = await import("COMPONENTS_URL/text-search.js");
const OPTIONS = [
  { component: "clip", name: { en: "CLIP" }, images: 0, embedded: 0, download_bytes: 0 },
  { component: "dino", name: { en: "DINO" }, images: 0, embedded: 0, download_bytes: 0 },
];
globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(),
  json: async () => ({ options: OPTIONS, default: "clip" }) });
const calls = [];
const box = (name) => {
  const element = document.createElement("div");
  element.append(document.createElement("input"));
  return { element, clear: () => calls.push([name, "clear"]) };
};
const imageSearch = box("name");
let field = null;
const textSearch = createTextSearch({ projectId: "p1", idPrefix: "t", signal: new AbortController().signal,
  onResults: () => {}, onClear: () => {}, onOptions: (options, chosen) => field?.onOptions(options,
    chosen) });
const picks = [];
const wrapped = { ...textSearch, element: textSearch.element, clear: () => calls.push(["content", "clear"]),
  pick: (value) => picks.push(value) };
field = mod.createDataSearch({ projectId: "p1", imageSearch, textSearch: wrapped });
await settle();
const menu = () => field.element.querySelector("#data-search-mode");
const choose = (value) => { menu().value = value; menu().dispatchEvent(new Event("change",
  { bubbles: true })); };
""".replace("COMPONENTS_URL", COMPONENTS)

SETTLE = "const settle = async () => { for (let i = 0; i < 6; i++) { await tick(); } };\n"


@needs_node
def test_the_images_toolbar_has_one_search_field_whose_menu_chooses_the_file_name_or_a_backbone():
    shown = dom_run(
        MODULE,
        SETTLE
        + PAGE
        + """
        const entries = menu().children.map((o) => [o.getAttribute("value"), o.textContent]);
        const start = [menu().value, imageSearch.element.hidden, wrapped.element.hidden,
                       textSearch.element.querySelector("select").hidden];
        choose("dino");
        const content = [menu().value, imageSearch.element.hidden, wrapped.element.hidden];
        choose("name");
        const name = [menu().value, imageSearch.element.hidden, wrapped.element.hidden];
        return { entries, start, content, name, picks, calls };
        """,
    )
    assert shown["entries"] == [
        ["name", "ui.data.search_mode.name"],
        ["clip", "ui.data.search_mode.content"],
        ["dino", "ui.data.search_mode.content"],
    ]
    assert shown["start"] == ["name", False, True, True]
    assert shown["content"] == ["dino", True, False]
    assert shown["name"] == ["name", False, True]
    assert shown["picks"] == ["dino"]


@needs_node
def test_changing_the_kind_clears_the_search_of_the_other_one_and_a_saved_view_shows_the_name_box():
    shown = dom_run(
        MODULE,
        SETTLE
        + PAGE
        + """
        choose("clip");
        choose("name");
        const afterTwo = calls.map((c) => c.join(":"));
        choose("clip");
        field.showName();
        return { afterTwo, mode: menu().value, hidden: [imageSearch.element.hidden, wrapped.element.hidden],
                 saved: localStorage.getItem("cl.data_search_mode.p1") };
        """,
    )
    assert shown["afterTwo"] == ["name:clear", "content:clear"]
    assert shown["mode"] == "name" and shown["hidden"] == [False, True]
    assert shown["saved"] == "content"


@needs_node
def test_the_search_by_content_hides_its_own_select_when_the_menu_offers_the_backbones():
    shown = dom_run(
        MODULE,
        SETTLE
        + PAGE
        + """
        const alone = createTextSearch({ projectId: "p1", idPrefix: "u", signal: new AbortController().signal,
          onResults: () => {}, onClear: () => {} });
        await settle();
        return { within: textSearch.element.querySelector("select").hidden,
          alone: alone.element.querySelector("select").hidden };
        """,
    )
    assert shown == {"within": True, "alone": False}


def test_the_menu_of_the_field_has_texts_in_both_languages():
    for lang in ("pt", "en"):
        words = texts(lang)
        assert "{name}" in words["ui.data.search_mode.content"] and words["ui.data.search_mode.label"]
