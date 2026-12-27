# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "label", "label-history.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

PAGE = (
    "const i18n = await import("
    + I18N_URL
    + """);
const words = {
  "ui.label.history.item": "item:{from}>{to}|{how}",
  "ui.label.history.none": "nothing",
  "ui.label.history.rejected": "rejected:{name}",
  "ui.label.history.forgot": "forgot:{name}",
  "ui.label.none_of_these": "None of these",
  "ui.label.via.click": "click", "ui.label.via.key": "key", "ui.label.via.unknown": "person",
};
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => words });
await i18n.setLanguage("en", false);
const classes = new Map([["a", { name: "Hail" }], ["b", { name: "Snow" }]]);
const day = (n) => `2026-12-0${n}T12:00:00Z`;
"""
)


@needs_node
def test_a_label_that_never_changed_has_no_lines():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        return [mod.historyLines(null, classes), mod.historyLines(undefined, classes),
          mod.historyLines({ classId: "a", at: day(1), history: [] }, classes)];
        """,
    )
    assert shown == [[], [], []]


@needs_node
def test_each_replaced_class_is_a_line_with_what_replaced_it_and_how_newest_first():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const label = { classId: "b", at: day(2), history: [
          { class: "a", at: day(0), replaced_at: day(1), replaced_via: "key" },
          { class: "c", at: day(1), replaced_at: day(2), replaced_via: "click" },
        ] };
        return mod.historyLines(label, classes);
        """,
    )
    assert len(shown) == 2
    assert shown[0].startswith("item:c>Snow|click")  # the newest first; a class that is gone shows its id
    assert shown[1].startswith("item:Hail>c|key")


@needs_node
def test_a_class_replaced_by_nothing_and_an_unknown_way_use_the_neutral_words():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const label = { classId: null, at: day(3), history: [{ class: "a", replaced_at: day(1), replaced_via: "teleport" }] };
        return mod.historyLines(label, classes);
        """,
    )
    assert len(shown) == 1 and shown[0].startswith("item:Hail>nothing|person")


@needs_node
def test_rejections_and_forgets_are_listed_in_time_with_the_changes():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const label = { classId: "b", at: day(2), history: [{ class: "a", replaced_at: day(2), replaced_via: "click" }],
          rejected: [{ class_id: "b", at: day(1), forgotten_at: day(3) }, { class_id: "a", at: null },
            { class_id: "a", kind: "none", at: day(4) }] };
        return mod.historyLines(label, classes).map((line) => line.split("|")[0].slice(0, 22));
        """,
    )
    # a rejected "None of these" says so, not the most probable class it kept
    assert shown == ["rejected:None of these", "forgot:Snow", "item:Hail>Snow", "rejected:Snow"]
