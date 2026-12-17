# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("shell", "activity-versions.js")


def _url(name):
    return json.dumps(STATIC_DIR.joinpath("js", "shell", name).as_uri())


SETUP = (
    "const i18n = await import("
    + _url("i18n.js")
    + ");\nconst project = await import("
    + _url("current-project.js")
    + """);
const words = {
  "ui.activity.versions.made": "m{model} made", "ui.activity.versions.made_auto": "m{model} made alone",
  "ui.activity.versions.current": "m{model} current", "ui.activity.versions.deleted": "m{model} deleted",
  "ui.activity.versions.auto_on": "auto on", "ui.activity.versions.auto_off": "auto off",
  "ui.activity.versions.none": "no history", "ui.activity.versions.no_project": "no project",
  "ui.activity.versions.unreadable": "unreadable",
};
let history = { events: [], notes: {} };
let fail = false;
globalThis.fetch = async (path) => {
  const url = String(path);
  if (fail && url.endsWith("/version-history")) throw new Error("offline");
  const data = url.startsWith("/api/i18n") ? words : history;
  return { ok: true, status: 200, headers: { get: () => null }, json: async () => data };
};
await i18n.setLanguage("en", false);
const list = document.createElement("ul");
list.dataset.showing = "versions";
document.body.append(list);
const when = "2026-12-01T10:00:00Z";
"""
)


@needs_node
def test_the_history_comes_from_its_route_and_names_every_event():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        project.setCurrentProject({ id: "p0001", name: "Cracks" });
        history = {
          events: ["made", "made", "current", "deleted", "auto_learn_on", "auto_learn_off", "other"].map((event, n) => ({
            event, type: "classification", version: n === 1 ? 2 : n + 1, at: when, auto: n === 1,
          })),
          notes: { 1: "first note", 2: "second", 3: "third" },
        };
        await mod.drawVersionHistory(list);
        return {
          texts: list.children.map((row) => row.querySelector("a").textContent),
          links: list.children.map((row) => row.querySelector("a").getAttribute("href")),
          notes: list.children.map((row) => row.querySelectorAll(".activity-phase").length),
          firstRow: list.children[0].textContent,
          deletedRow: list.children[3].textContent,
        };
        """,
    )
    assert shown["texts"] == [
        "m1 made",
        "m2 made alone",
        "m3 current",
        "m4 deleted",
        "auto on",
        "auto off",
        "other",
    ]
    assert set(shown["links"]) == {"#/p/p0001/models/versions"}
    assert "first note" in shown["firstRow"] and "note" not in shown["deletedRow"]
    assert shown["notes"][0] == 2


def test_every_event_text_has_its_model_placeholder_in_the_language_files():
    for language in ("en", "pt"):
        words = texts(language)
        for event in ("made", "made_auto", "current", "deleted"):
            assert "{model}" in words[f"ui.activity.versions.{event}"]
        assert words["ui.activity.versions.auto_on"] and words["ui.activity.versions.auto_off"]


@needs_node
def test_the_list_says_when_there_is_no_project_no_history_or_it_cannot_be_read_and_caps_the_rows():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        project.setCurrentProject(null);
        await mod.drawVersionHistory(list);
        const noProject = list.textContent;
        project.setCurrentProject({ id: "p0001", name: "Cracks" });
        await mod.drawVersionHistory(list);
        const none = list.textContent;
        history = { events: Array.from({ length: 80 }, (_, n) => ({ event: "made", type: "classification", version: n, at: when })), notes: {} };
        await mod.drawVersionHistory(list);
        const rows = list.children.length;
        fail = true;
        await mod.drawVersionHistory(list);
        return { noProject, none, rows, cap: mod.MAX_VERSION_ROWS, unreadable: list.textContent };
        """,
    )
    assert shown == {
        "noProject": "no project",
        "none": "no history",
        "rows": 50,
        "cap": 50,
        "unreadable": "unreadable",
    }


@needs_node
def test_a_late_answer_never_replaces_another_chip():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        project.setCurrentProject({ id: "p0001", name: "Cracks" });
        history = { events: [{ event: "made", type: "classification", version: 1, at: when }], notes: {} };
        const pending = mod.drawVersionHistory(list);
        list.dataset.showing = "done";
        list.replaceChildren("jobs of another chip");
        await pending;
        const replaced = list.textContent;
        list.dataset.showing = "versions";
        await mod.drawVersionHistory(list);
        return { replaced, drawn: list.textContent };
        """,
    )
    assert shown["replaced"] == "jobs of another chip" and "made" in shown["drawn"]
