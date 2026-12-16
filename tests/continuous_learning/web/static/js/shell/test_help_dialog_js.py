from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts


@needs_node
def test_the_help_names_the_screen_of_each_address():
    routes = (
        '[{kind: "projects"}, {kind: "settings"}, {kind: "not-found"},'
        ' {kind: "project", section: "label"}, {kind: "project", section: "settings"}]'
    )
    screens = node_json(("shell", "help-dialog.js"), "helpScreen", f"{routes}.map(helpScreen)")
    assert screens == ["projects", "app_settings", "projects", "label", "settings"]


def test_the_help_links_the_guide_keeps_only_terms_and_indents_both_lists_alike():
    code = read_static("js", "shell", "help-dialog.js")
    assert 'el("a", { href: t("ui.help.guide_url"), target: "_blank", rel: "noopener noreferrer"' in code
    assert "shift_n" not in code
    for language, url in (("en", "#readme"), ("pt", "docs/GUIA.pt-BR.md")):
        words = texts(language)
        assert words["ui.help.guide_url"].endswith(url) and "ui.help.terms.shift_n" not in words
    css = read_static("css", "app.css")
    assert (
        ".help-loop, .help-terms { margin: 0 0 var(--space-2); padding-inline-start: var(--space-5); }" in css
    )
