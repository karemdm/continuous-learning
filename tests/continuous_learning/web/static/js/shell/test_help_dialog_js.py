# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_static

from continuous_learning.core.errors import texts

MODULE = ("shell", "help-dialog.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

SETUP = (
    "const i18n = await import("
    + I18N_URL
    + """);
const words = {
  "ui.help.title": "Help", "ui.hotkeys.title": "Shortcuts", "ui.close": "Close",
  "ui.help.guide": "Guide", "ui.help.guide_url": "https://example.test/#readme",
  "ui.help.next": "Next step", "ui.help.open_overview": "Overview",
  "ui.help.terms.kept": "Kept is a view", "area.data": "Data", "area.models": "Models",
};
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => words });
await i18n.setLanguage("en", false);
const openAt = (hash) => {
  globalThis.location = { hash };
  mod.showHelp();
  return [...document.body.querySelectorAll("dialog")].at(-1);
};
"""
)


@needs_node
def test_the_help_names_the_screen_of_each_address():
    routes = (
        '[{kind: "projects"}, {kind: "settings"}, {kind: "not-found"},'
        ' {kind: "project", section: "label"}, {kind: "project", section: "settings"}, {kind: "activity"}]'
    )
    screens = dom_run(MODULE, f"return {routes}.map(mod.helpScreen);")
    assert screens == ["projects", "app_settings", "projects", "label", "settings", "activity"]


@needs_node
def test_the_help_links_the_guide_and_the_areas_of_a_project_and_leaves_the_links_out_of_the_lists():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const project = openAt("#/p/p0001/data");
        const links = project.querySelectorAll("a").map((a) => [a.textContent, a.getAttribute("href")]);
        const guide = project.querySelector(".help-guide").querySelector("a");
        const guideAttrs = [guide.getAttribute("target"), guide.getAttribute("rel"), guide.getAttribute("href")];
        const apps = openAt("#/projects");
        return {
          links, guideAttrs,
          terms: project.querySelector(".help-terms").children.length,
          appLinks: apps.querySelector(".help-terms").querySelectorAll("a").length,
          appNext: apps.querySelector(".help-body").textContent.includes("Next step"),
          loop: project.querySelector(".help-loop").children.length,
        };
        """,
    )
    assert ["Overview", "#/p/p0001/overview"] in shown["links"]
    assert ["Data", "#/p/p0001/data"] in shown["links"]
    assert shown["guideAttrs"] == ["_blank", "noopener noreferrer", "https://example.test/#readme"]
    assert shown["terms"] == 12 and shown["loop"] == 5
    assert shown["appLinks"] == 0 and shown["appNext"] is False


@needs_node
def test_the_help_opens_the_shortcuts_only_after_it_has_closed():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const help = openAt("#/projects");
        const [, keys] = [...help.querySelector(".dialog-foot").querySelectorAll("button")];
        keys.click();
        await tick();
        await tick();
        const dialogs = [...document.body.querySelectorAll("dialog")];
        return {
          helpGone: !document.body.contains(help),
          titles: dialogs.map((d) => d.querySelector(".dialog-title").textContent),
        };
        """,
    )
    assert shown == {"helpGone": True, "titles": ["Shortcuts"]}


@needs_node
def test_the_help_is_written_again_when_the_language_changes_and_stops_following_when_closed():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const help = openAt("#/projects");
        Object.assign(words, { "ui.help.title": "Ajuda", "ui.hotkeys.title": "Atalhos", "ui.close": "Fechar" });
        await i18n.setLanguage("pt", false);
        const written = {
          title: help.querySelector(".dialog-title").textContent,
          foot: [...help.querySelector(".dialog-foot").querySelectorAll("button")].map((b) => b.textContent),
          guide: help.querySelector(".help-guide").textContent,
        };
        help.querySelector(".dialog-foot").querySelector("button").click();
        await tick();
        words["ui.help.title"] = "Aide";
        await i18n.setLanguage("pt", false);
        return { written, listeners: document.listeners["cl:language"].length };
        """,
    )
    assert shown["written"]["title"] == "Ajuda" and shown["written"]["foot"] == ["Atalhos", "Fechar"]
    assert shown["listeners"] == 0


def test_the_help_guide_is_a_link_of_the_language_and_the_lists_are_indented_alike():
    for language, url in (("en", "#readme"), ("pt", "docs/GUIA.pt-BR.md")):
        words = texts(language)
        assert words["ui.help.guide_url"].endswith(url) and "ui.help.terms.shift_n" not in words
    css = read_static("css", "app.css")
    assert (
        ".help-loop, .help-terms { margin: 0 0 var(--space-2); padding-inline-start: var(--space-5); }" in css
    )


@needs_node
def test_the_help_opens_at_the_top_with_the_focus_on_the_close_button():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const help = openAt("#/projects");
        const body = help.querySelector(".dialog-body");
        body.scrollTop = 400;
        help.scrollTop = 400;
        return {
          onClose: document.activeElement === help.querySelector(".dialog-head .btn"),
          onLink: document.activeElement.tagName === "A",
        };
        """,
    )
    assert shown == {"onClose": True, "onLink": False}


@needs_node
def test_the_help_of_a_screen_speaks_of_the_variant_its_project_asked_for():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.setScreenVariant("p1", "label", "label_anomaly");
        mod.setScreenVariant("p2", "label", null);
        const texts = (hash) => [...openAt(hash).querySelectorAll(".help-body > p")].slice(0, 2).map((p) => p.textContent);
        return { anomaly: texts("#/p/p1/label"), other: texts("#/p/p2/label") };
        """,
    )
    assert shown == {
        "anomaly": ["ui.help.screen.label_anomaly.what", "ui.help.screen.label_anomaly.do"],
        "other": ["ui.help.screen.label.what", "ui.help.screen.label.do"],
    }
