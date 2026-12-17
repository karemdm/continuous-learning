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
    + """);
const words = {
  "ui.activity.versions.made": "m{model} made", "ui.activity.versions.made_auto": "m{model} made alone",
  "ui.activity.versions.current": "m{model} current", "ui.activity.versions.deleted": "m{model} deleted",
  "ui.activity.versions.auto_on": "auto on", "ui.activity.versions.auto_off": "auto off",
  };
globalThis.fetch = async () => ({ ok: true, status: 200, headers: { get: () => null }, json: async () => words });
await i18n.setLanguage("en", false);
const list = document.createElement("ul");
document.body.append(list);
const when = "2026-12-01T10:00:00Z";
"""
)


@needs_node
def test_every_event_of_the_history_is_named_and_links_to_the_versions():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const answer = {
          events: ["made", "made", "current", "deleted", "auto_learn_on", "auto_learn_off", "other"].map((event, n) => ({
            event, type: "classification", version: n === 1 ? 2 : n + 1, at: when, auto: n === 1,
          })),
          notes: { 1: "first note", 2: "second", 3: "third" },
        };
        list.replaceChildren(...answer.events.map((event) => mod.eventRow("p0001", event, answer.notes, false)));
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
