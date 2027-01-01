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
          foot: dialog.querySelector(".dialog-foot"),
          label: dialog.querySelector(".dialog-head").querySelector("button").getAttribute("aria-label"),
        };
        """,
    )
    assert shown == {
        "title": "Atalhos",
        "meaning": "Demonstração",
        "foot": None,
        "label": "Fechar",
    }  # the X is the only close control


@needs_node
def test_the_shortcuts_are_grouped_in_order_with_one_row_per_key_in_a_group():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const parts = mod.groupShortcuts([
          { label: "Enter", description: "Close the polygon", group: "shapes" },
          { label: "?", description: "Show this list", group: null },
          { label: "Enter", description: "Accept", group: "suggestions" },
          { label: "Enter", description: "Add a square", group: "shapes" },
          { label: "Enter", description: "Add a square", group: "shapes" },
          { label: "Z", description: "Odd", group: "unknown" },
        ]);
        words["ui.hotkeys.group.general"] = "General";
        words["ui.hotkeys.group.shapes"] = "Shapes";
        await i18n.setLanguage("en", false);
        hotkeys.registerHotkey({ codes: ["KeyQ"], label: "Q", group: "shapes", description: () => "Shape key", handler() {} });
        mod.showShortcuts();
        const dialog = document.body.querySelector("dialog");
        return {
          parts: parts.map((part) => [part.group, part.rows.map((row) => [row.label, row.meanings])]),
          titles: dialog.querySelectorAll(".shortcuts-title").map((node) => node.textContent),
        };
        """,
    )
    assert shown["parts"] == [
        ["general", [["?", ["Show this list"]]]],
        ["shapes", [["Enter", ["Close the polygon", "Add a square"]]]],
        ["suggestions", [["Enter", ["Accept"]]]],
        ["unknown", [["Z", ["Odd"]]]],
    ]
    assert shown["titles"] == ["General", "Shapes"]


def test_every_group_of_the_list_has_a_title_in_each_language():
    source = STATIC_DIR.joinpath("js", "shell", "shortcuts-dialog.js").read_text(encoding="utf-8")
    block = source[source.index("export const SHORTCUT_GROUPS = [") : source.index("];")]
    groups = [part.strip(' "\n,') for part in block.split("[", 1)[1].split(",") if part.strip(' "\n,')]
    assert "general" in groups and "suggestions" in groups
    for lang in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert all(f"ui.hotkeys.group.{group}" in words for group in groups), lang
