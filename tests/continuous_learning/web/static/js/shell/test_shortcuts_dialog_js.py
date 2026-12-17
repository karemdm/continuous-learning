# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("shell", "shortcuts-dialog.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
HOTKEYS_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri())

SETUP = (
    "const i18n = await import("
    + I18N_URL
    + """);
const hotkeys = await import("""
    + HOTKEYS_URL
    + """);
let words = { "ui.hotkeys.title": "Shortcuts", "ui.hotkeys.off": "Off", "ui.close": "Close", "ui.demo": "Demo" };
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => words });
await i18n.setLanguage("en", false);
hotkeys.registerHotkey({ codes: ["KeyD"], label: "D", description: () => i18n.t("ui.demo"), handler() {} });
"""
)


@needs_node
def test_the_shortcuts_dialog_lists_the_keys_and_notes_when_they_are_off():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.showShortcuts();
        const dialog = document.body.querySelector("dialog");
        const rows = () => dialog.querySelectorAll("dt").map((node) => node.textContent);
        const on = { title: dialog.querySelector(".dialog-title").textContent, rows: rows(), note: dialog.querySelector("p") };
        hotkeys.setHotkeysEnabled(false);
        document.dispatchEvent(new CustomEvent("cl:language"));
        return { title: on.title, rows: on.rows, noNote: on.note === null, off: dialog.querySelector("p")?.textContent };
        """,
    )
    assert shown["title"] == "Shortcuts" and "D" in shown["rows"] and shown["noNote"] is True
    assert shown["off"] == "Off"


@needs_node
def test_the_shortcuts_dialog_is_written_again_when_the_language_changes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.showShortcuts();
        const dialog = document.body.querySelector("dialog");
        words = { "ui.hotkeys.title": "Atalhos", "ui.close": "Fechar", "ui.demo": "Demonstração" };
        await i18n.setLanguage("pt", false);
        return {
          title: dialog.querySelector(".dialog-title").textContent,
          meaning: dialog.querySelector("dd").textContent,
          close: dialog.querySelector(".dialog-foot").querySelector("button").textContent,
          label: dialog.querySelector(".dialog-head").querySelector("button").getAttribute("aria-label"),
        };
        """,
    )
    assert shown == {"title": "Atalhos", "meaning": "Demonstração", "close": "Fechar", "label": "Fechar"}
