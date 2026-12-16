from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts

SECTIONS = ("general", "shortcuts", "templates", "components", "storage")


def test_app_settings_is_split_into_sections_shown_one_at_a_time(client):
    page = client.get("/").text
    view = page[page.index('<template id="view-settings">') :].split("</template>")[0]
    assert 'role="tablist" aria-orientation="vertical"' in view
    for name in SECTIONS:
        assert f'data-settings-tab="{name}"' in view and f'data-settings-panel="{name}"' in view, name
    # the components have a card of their own; the storage card keeps the caches
    assert "data-components-body" in view and "data-storage-body" in view
    main = read_static("js", "main.js")
    assert (
        'showStorage(page.querySelector("#storage-card"), page.querySelector("[data-components-body]"));'
        in main
    )
    assert "showSettingsSections(page);" in main
    code = read_static("js", "components", "settings-sections.js")
    assert "panel.hidden = panel.dataset.settingsPanel !== name;" in code
    assert (
        'tab.setAttribute("aria-selected", String(chosen));' in code
        and "writeSetting(SECTION_KEY, name);" in code
    )
    assert "componentsBody.replaceChildren(...sections);" in read_static(
        "js", "components", "storage-card.js"
    )
    css = read_static("css", "app.css")
    assert ".settings-layout { display: grid; grid-template-columns: 13rem minmax(0, 1fr);" in css
    for lang in ("pt", "en"):
        words = texts(lang)
        assert (
            all(words[f"ui.settings.section.{name}"] for name in SECTIONS) and words["ui.settings.sections"]
        )
