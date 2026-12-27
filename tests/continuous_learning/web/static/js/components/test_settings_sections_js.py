# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.core.errors import texts

SECTIONS = ("general", "shortcuts", "templates", "components", "storage")

# the settings page of the template: a vertical list of tabs and one panel per section
PAGE = """
globalThis.location = { hash: "" };
globalThis.history = { replaceState: (_state, _title, url) => { location.hash = url; } };
const page = () => {
  const root = document.createElement("div");
  const nav = document.createElement("div");
  nav.className = "settings-nav";
  root.append(nav);
  for (const name of ["general", "shortcuts", "templates", "components", "storage"]) {
    const tab = document.createElement("button");
    tab.dataset.settingsTab = name;
    const panel = document.createElement("section");
    panel.dataset.settingsPanel = name;
    nav.append(tab);
    root.append(panel);
  }
  document.body.replaceChildren(root);
  mod.showSettingsSections(root);
  return root;
};
const shown = (root) => [[...root.querySelectorAll("[data-settings-panel]")].filter((panel) => !panel.hidden).map((panel) => panel.dataset.settingsPanel),
  [...root.querySelectorAll("[data-settings-tab]")].map((tab) => [tab.getAttribute("aria-selected"), tab.tabIndex])];
"""


def test_app_settings_is_split_into_sections_in_the_page(client):
    page = client.get("/").text
    view = page[page.index('<template id="view-settings">') :].split("</template>")[0]
    assert 'role="tablist" aria-orientation="vertical"' in view
    for name in SECTIONS:
        assert f'data-settings-tab="{name}"' in view and f'data-settings-panel="{name}"' in view, name
    # the components have a card of their own; the storage card keeps the caches
    assert "data-components-body" in view and "data-storage-body" in view
    # the trash of deleted projects is a tab too, with its count, and has no page of its own
    assert 'data-settings-tab="trash"' in view and "data-trash-count" in view and "data-trash-body" in view
    assert '<template id="view-trash">' not in page


@needs_node
def test_the_sections_show_one_at_a_time_and_a_bare_settings_address_opens_general():
    result = dom_run(
        ("components", "settings-sections.js"),
        PAGE
        + """
        const first = page();
        const opening = shown(first);
        first.querySelector('[data-settings-tab="storage"]').click();
        const clicked = shown(first);
        const kept = localStorage.getItem("cl.settings_section");
        const address = location.hash;
        location.hash = "#/settings/shortcuts";
        const linked = shown(page())[0];
        location.hash = "#/settings";
        return { opening, clicked, kept, address, linked, again: shown(page())[0] };
        """,
    )
    assert result["opening"][0] == ["general"]
    assert result["clicked"] == [["storage"], [["false", -1]] * 4 + [["true", 0]]]
    assert result["kept"] == "storage" and result["again"] == ["general"]
    assert result["address"] == "#/settings/storage"  # reload and a shared link open this tab
    assert result["linked"] == ["shortcuts"]


@needs_node
def test_a_tab_tells_the_shell_the_address_it_wrote():
    # the address is replaced without a hashchange: the breadcrumb and the title kept the tab opened first
    heard = dom_run(
        ("components", "settings-sections.js"),
        PAGE
        + """
        const root = page();
        const addresses = [];
        document.addEventListener(mod.TAB_EVENT, () => addresses.push(location.hash));
        root.querySelector('[data-settings-tab="storage"]').click();
        root.querySelector('[data-settings-tab="general"]').click();
        return addresses;
        """,
    )
    assert heard == ["#/settings/storage", "#/settings"]


@needs_node
def test_a_section_opened_from_its_tab_is_told_to_read_its_numbers_again():
    result = dom_run(
        ("components", "settings-sections.js"),
        PAGE
        + """
        const root = page();
        const heard = [];
        for (const panel of root.querySelectorAll("[data-settings-panel]")) {
          panel.addEventListener(mod.SHOWN_EVENT, () => heard.push(panel.dataset.settingsPanel));
        }
        const tab = (name) => root.querySelector(`[data-settings-tab="${name}"]`);
        tab("storage").click();
        tab("storage").click();
        tab("general").click();
        tab("storage").click();
        return heard;
        """,
    )
    assert result == ["storage", "general", "storage"]  # a click on the tab already open reads nothing


@needs_node
def test_the_arrow_keys_walk_the_sections():
    result = dom_run(
        ("components", "settings-sections.js"),
        PAGE
        + """
        const root = page();
        const press = (key) => {
          const event = new Event("keydown", { bubbles: true, cancelable: true });
          event.key = key;
          document.activeElement.dispatchEvent(event);
          return document.activeElement.dataset.settingsTab;
        };
        root.querySelector('[data-settings-tab="general"]').focus();
        return [press("ArrowDown"), press("ArrowUp"), press("ArrowUp"), press("Home"), press("End"), shown(root)[0]];
        """,
    )
    assert result == ["shortcuts", "general", "storage", "general", "storage", ["storage"]]


def test_the_settings_page_starts_its_sections_and_lays_them_out_side_by_side():
    # the start of the whole page, the stylesheet and the text files: no runtime equivalent in Node
    main = read_static("js", "main.js")
    assert (
        'showStorage(page.querySelector("#storage-card"), page.querySelector("[data-components-body]"), stop.signal);'
        in main
    )
    assert "showSettingsSections(page);" in main
    css = read_static("css", "app.css")
    assert ".settings-layout { display: grid; grid-template-columns: 13rem minmax(0, 1fr);" in css
    for lang in ("pt", "en"):
        words = texts(lang)
        assert (
            all(words[f"ui.settings.section.{name}"] for name in SECTIONS) and words["ui.settings.sections"]
        )


@needs_node
def test_a_section_loads_its_data_once_when_it_is_first_in_view():
    result = dom_run(
        ("components", "settings-sections.js"),
        PAGE
        + """
        const root = page();
        const loaded = [];
        mod.loadWhenShown(root, ["general"], () => loaded.push("general"));
        mod.loadWhenShown(root, ["storage", "components"], () => loaded.push("storage"));
        mod.loadWhenShown(root, ["templates"], () => loaded.push("templates"));
        const opening = [...loaded];
        const tab = (name) => root.querySelector(`[data-settings-tab="${name}"]`);
        tab("components").click();
        tab("storage").click();
        tab("general").click();
        tab("components").click();
        return { opening, loaded };
        """,
    )
    assert result == {"opening": ["general"], "loaded": ["general", "storage"]}
