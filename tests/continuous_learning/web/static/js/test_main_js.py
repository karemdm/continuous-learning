"""Checks of static/js/main.js: how the router shows a project that cannot be read."""

from tests.continuous_learning.web.test_pages import STATIC_DIR, read_static


def test_an_unreachable_app_is_not_shown_as_a_missing_project():
    # any failure to read the project said "Project not found", with no way to try again
    main = read_static("js", "main.js")
    assert 'kind: failure === null ? "not-found" : "offline"' in main
    assert 'offline: "view-offline"' in main
    assert 'page.querySelectorAll("[data-retry]")' in main
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    offline = page[page.index('<template id="view-offline">') :]
    offline = offline[: offline.index("</template>")]
    assert 'data-i18n="ui.offline.title"' in offline and "data-retry" in offline
    for name in ("data", "label", "models", "evaluate"):
        section = page[page.index(f'id="{name}-error-text"') :]
        assert "data-retry" in section[: section.index("</section>")]
