# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_static

MODULE = ("shell", "palette.js")


def _url(name):
    return json.dumps(STATIC_DIR.joinpath("js", "shell", name).as_uri())


SETUP = (
    "const i18n = await import("
    + _url("i18n.js")
    + ");\nconst hotkeys = await import("
    + _url("hotkeys.js")
    + ");\nconst project = await import("
    + _url("current-project.js")
    + """);
const words = {
  "ui.palette.title": "Palette", "ui.palette.search": "Search", "ui.palette.none": "No results",
  "ui.palette.count.one": "{count} result", "ui.palette.count.other": "{count} results",
  "ui.palette.group.command": "Commands", "ui.palette.group.project": "Projects", "ui.palette.group.class": "Classes",
  "ui.palette.group.image": "Images", "ui.palette.current": "Current", "ui.type.detection.chip": "Detection",
};
const answers = {
  "/api/projects": { projects: [{ id: "p0001", name: "Cracks" }, { id: "p0002", name: "Welds" }] },
  "/api/projects/p0001/types": { types: [{ id: "classification", classes: [{ id: "c1", name: "Hail", color: "#fff" }] }] },
};
globalThis.fetch = async (path) => {
  const url = String(path);
  const data = url.startsWith("/api/i18n") ? words : answers[url.split("?")[0]] ?? { items: [{ id: 7, name: "crack-7.png" }] };
  return { ok: true, status: 200, headers: { get: () => null }, json: async () => data };
};
await i18n.setLanguage("en", false);
const log = [];
hotkeys.registerHotkey({ id: "go.data", codes: ["KeyD"], label: "D", description: () => "Go to Data", handler: () => log.push("data") });
hotkeys.registerHotkey({ id: "palette.open", codes: ["KeyK"], mod: true, label: "Ctrl K", description: () => "Palette", handler() {} });
const open = async (extra = {}) => {
  mod.showPalette({ go: (href) => log.push(href), ...extra });
  await tick();
  await tick();
  return document.body.querySelector("dialog");
};
const typed = (dialog, text) => {
  const input = dialog.querySelector(".palette-input");
  input.value = text;
  input.dispatchEvent(new Event("input", { bubbles: true }));
};
const names = (dialog) => dialog.querySelectorAll(".palette-name").map((node) => node.textContent);
const groups = (dialog) => dialog.querySelectorAll(".palette-group-title").map((node) => node.textContent);
const press = (dialog, key) => {
  const event = Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key });
  dialog.querySelector(".palette-input").dispatchEvent(event);
  return event;
};
"""
)


@needs_node
def test_the_results_are_the_commands_without_the_palette_then_projects_classes_and_images():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const results = mod.buildResults({
          projects: [{ id: "p0001", name: "Cracks", types: ["detection"] }], classes: [{ id: "c1", name: "Hail" }],
          images: [{ id: 7, name: "crack-7.png" }], projectId: "p0001",
        }, (href) => log.push(href));
        results.forEach((item) => item.run());
        return { ids: results.map((item) => item.id), details: results.map((item) => item.detail ?? null), kinds: results.map((item) => item.kind), log, matched: results.map((item) => Boolean(item.matched)) };
        """,
    )
    assert shown["ids"] == ["go.data", "project.p0001", "class.c1", "image.7"]
    assert shown["kinds"] == ["command", "project", "class", "image"]
    assert shown["log"][0] == "data" and shown["log"][1].endswith("/p/p0001/overview")
    assert shown["details"] == [
        None,
        "Detection · Current",
        "Cracks",
        None,
    ]  # a project names its types and the open one; a class names its project
    assert "class=c1" in shown["log"][2] and "ids=7" in shown["log"][3]
    assert all("tab=images" in href for href in shown["log"][2:])  # the filter shows on Images
    assert shown["matched"] == [False, False, False, True]


@needs_node
def test_the_palette_opens_as_a_light_panel_with_the_results_grouped_by_kind_typed_or_not():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        project.setCurrentProject(null);
        const dialog = await open();
        const light = {
          panel: dialog.classList.contains("dialog-palette"),
          headButtons: dialog.querySelector(".dialog-head").querySelectorAll("button").length,
          noFoot: dialog.querySelector(".dialog-foot") === null,
          title: dialog.querySelector(".dialog-title").textContent,
          label: dialog.querySelector(".palette-input").getAttribute("aria-label"),
          focus: document.activeElement === dialog.querySelector(".palette-input"),
        };
        const mixed = groups(dialog);
        typed(dialog, "go to");
        const commandsOnly = groups(dialog);
        typed(dialog, "cr");
        const projectsOnly = groups(dialog);
        return { light, mixed, commandsOnly, projectsOnly, names: names(dialog), tags: dialog.querySelectorAll(".palette-detail").length };
        """,
    )
    assert shown["light"] == {
        "panel": True,
        "headButtons": 0,
        "noFoot": True,
        "title": "Palette",
        "label": "Search",
        "focus": True,
    }
    assert shown["mixed"] == ["Commands", "Projects"]
    assert shown["commandsOnly"] == ["Commands"] and shown["projectsOnly"] == ["Projects"]
    assert shown["names"] == ["Cracks"] and shown["tags"] == 0  # no kind written on the rows


@needs_node
def test_the_count_shows_under_the_results_and_no_results_says_so():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        project.setCurrentProject(null);
        const dialog = await open();
        const status = dialog.querySelector(".palette-status");
        const withResults = status.textContent;
        typed(dialog, "zzzz nothing");
        return { withResults, none: status.textContent, hidden: status.classList.contains("sr-only") };
        """,
    )
    assert shown == {"withResults": "3 results", "none": "No results", "hidden": False}


@needs_node
def test_arrow_keys_move_the_highlight_enter_and_a_click_run_the_result_and_close_first():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        project.setCurrentProject(null);
        const dialog = await open();
        const input = dialog.querySelector(".palette-input");
        const selected = () => dialog.querySelectorAll(".palette-option").findIndex((o) => o.getAttribute("aria-selected") === "true");
        const first = [selected(), input.getAttribute("aria-activedescendant")];
        press(dialog, "ArrowDown");
        const down = selected();
        press(dialog, "ArrowDown");
        press(dialog, "ArrowDown");
        const clamped = selected();
        press(dialog, "ArrowUp");
        press(dialog, "Enter");
        const afterEnter = { log: [...log], open: document.body.contains(dialog) };
        const again = await open();
        again.querySelector(".palette-option").click();
        return { first, down, clamped, afterEnter, afterClick: log.slice(1), open: document.body.contains(again) };
        """,
    )
    assert shown["first"][0] == 0 and shown["first"][1].endswith("-0")
    assert shown["down"] == 1 and shown["clamped"] == 2
    assert shown["afterEnter"]["open"] is False
    assert [item.rsplit("/", 2)[-2:] for item in shown["afterEnter"]["log"]] == [["p0001", "overview"]]
    assert shown["afterClick"] == ["data"] and shown["open"] is False


@needs_node
def test_a_project_open_adds_its_classes_and_the_images_found_by_name():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        project.setCurrentProject({ id: "p0001", name: "Cracks" });
        const dialog = await open();
        const initial = names(dialog);
        const details = dialog.querySelectorAll(".palette-detail").map((n) => n.textContent);
        typed(dialog, "crack");
        await new Promise((done) => setTimeout(done, 400));
        return { initial, found: names(dialog), groups: groups(dialog), details };
        """,
    )
    assert "Hail" in shown["initial"] and "Cracks" in shown["initial"]
    assert "crack-7.png" in shown["found"] and shown["groups"][-1] == "Images"
    assert shown["details"] == ["Current", "Cracks"]  # the open project is marked; a class names its project


@needs_node
def test_the_palette_is_written_again_when_the_language_changes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        project.setCurrentProject(null);
        const dialog = await open();
        words["ui.palette.title"] = "Paleta";
        words["ui.palette.search"] = "Buscar";
        await i18n.setLanguage("pt", false);
        return { title: dialog.querySelector(".dialog-title").textContent, label: dialog.querySelector(".palette-input").getAttribute("aria-label") };
        """,
    )
    assert shown == {"title": "Paleta", "label": "Buscar"}


def test_the_light_panel_hides_the_head_and_the_foot_in_the_style_sheet():
    css = read_static("css", "shell.css")
    assert ".dialog-palette .dialog-head, .dialog-palette .dialog-foot { display: none; }" in css


@needs_node
def test_the_search_box_is_a_plain_text_field_so_one_esc_closes_the_palette():
    kind = dom_run(
        MODULE,
        SETUP
        + """
        const dialog = await open();
        return dialog.querySelector(".palette-input").getAttribute("type");
        """,
    )
    assert kind == "text"
