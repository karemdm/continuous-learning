# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_help_button_opens_the_help_of_the_screen_on_display():
    shown = dom_run(
        ("shell", "topbar.js"),
        """
        const make = (tag, id, parent = document.body) => {
          const node = document.createElement(tag);
          node.setAttribute("id", id);
          parent.append(node);
          return node;
        };
        const menu = make("div", "app-menu");
        make("button", "app-menu-button", menu);
        make("div", "app-menu-panel", menu);
        make("button", "theme-button");
        const help = make("button", "help-button");
        make("button", "palette-button");
        globalThis.location = { hash: "#/p/p0001/data" };
        mod.initTopbar();
        help.click();
        const dialog = document.body.lastElementChild;
        const text = dialog.textContent;
        return { what: text.includes("ui.help.screen.data.what"),
          todo: text.includes("ui.help.screen.data.do"), shortcuts: dialog.querySelector(".dialog-foot").textContent.includes("ui.hotkeys.title") };
        """,
    )
    assert shown["what"] is True and shown["todo"] is True  # what the screen is and what to do there
    assert shown["shortcuts"] is True  # the shortcuts are one step further, not the help itself


def test_the_help_button_is_named_help_in_the_page_and_the_texts_exist(client):
    # "?" only listed the shortcuts, so a first-time user found no help
    page = client.get("/").text
    button = page[page.index('id="help-button"') : page.index("</button>", page.index('id="help-button"'))]
    assert "ui.help.title" in button and "ui.hotkeys.title" not in button
    assert ".topbar-help { display: none; }" not in read_static("css", "shell.css")  # phones get help too
    screens = ("projects", "app_settings", "overview", "data", "label", "models", "evaluate", "settings")
    steps = ("data", "label", "learn", "review", "evaluate")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert all(texts[f"ui.help.screen.{screen}.{part}"] for screen in screens for part in ("what", "do"))
        assert all(texts[f"ui.help.loop.{step}"] for step in steps)


@needs_node
def test_every_tab_of_the_app_settings_but_general_is_named_in_the_breadcrumb():
    # only Trash had its crumb: Storage, Shortcuts... read "App settings" while the title named the tab
    crumbs = dom_run(
        ("shell", "topbar.js"),
        """
        const nav = document.createElement("nav");
        nav.setAttribute("id", "breadcrumb");
        nav.append(document.createElement("ol"));
        document.body.append(nav);
        const crumbs = (tab) => {
          mod.drawBreadcrumb({ kind: "settings", tab }, "");
          return [...nav.querySelectorAll(".crumb-text")].map((crumb) => [crumb.textContent, crumb.getAttribute("href")]);
        };
        return [null, "general", "storage", "trash"].map(crumbs);
        """,
    )
    app = ["ui.nav.app_settings", None]
    linked = ["ui.nav.app_settings", "#/settings"]
    assert crumbs == [
        [app],
        [app],
        [linked, ["ui.settings.section.storage", None]],
        [linked, ["ui.trash.title", None]],
    ]
