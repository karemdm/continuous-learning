# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "class-set.js")

CLASSES = """
const classes = new Map([
  ["c1", { id: "c1", name: "sky", color: "#1f5fbf" }],
  ["c2", { id: "c2", name: "tree", color: "#00a37a" }],
]);
"""


@needs_node
def test_the_classes_of_a_label_and_none_of_these_are_read_from_the_label_or_the_list():
    shown = dom_run(
        MODULE,
        """
        const several = { label: { class_id: "c1", classes: ["c1", "c2"], source: "human" } };
        const one = { label: { class_id: "c1", source: "human" } };
        const listed = { label: null, complete: true };
        const boxes = { label: null, complete: true, status: "complete" };
        const kept = { label: null, complete: true };
        mod.adaptNone(kept);
        return {
          several: mod.labelClasses(several), one: mod.labelClasses(one), unlabeled: mod.labelClasses({ label: null }),
          none: [mod.isNoneOfThese(listed), mod.isNoneOfThese(kept), mod.isNoneOfThese(boxes), mod.isNoneOfThese(one), mod.isNoneOfThese(null)],
          adapted: kept.label,
        };
        """,
    )
    assert shown["several"] == ["c1", "c2"] and shown["one"] == ["c1"] and shown["unlabeled"] == []
    assert shown["none"] == [True, True, False, False, False]  # a type of boxes says complete with its status
    assert shown["adapted"] == {"class_id": None, "classes": [], "source": "human", "rev": 0}


@needs_node
def test_a_thumbnail_shows_the_first_class_and_how_many_more_or_none_of_these():
    shown = dom_run(
        MODULE,
        CLASSES
        + """
        const read = (chips) => chips.map((chip) => [chip.className, chip.textContent, chip.getAttribute("title")]);
        return {
          several: read(mod.miniSetChips({ label: { class_id: "c1", classes: ["c1", "c2"], source: "human" } }, classes)),
          one: read(mod.miniSetChips({ label: { class_id: "c2", classes: ["c2"], source: "human" } }, classes)).length,
          none: read(mod.miniSetChips({ label: null, complete: true }, classes)),
          gone: mod.miniSetChips({ label: { class_id: "c9", classes: ["c9"], source: "human" } }, classes).length,
          said: [mod.setText({ label: { class_id: "c1", classes: ["c1", "c2"] } }, classes), mod.setText({ label: { class_id: "c1" } }, classes),
            mod.setText({ label: null, complete: true }, classes)],
        };
        """,
    )
    assert shown["several"][1] == ["set-more", "+1", "tree"]
    assert "person-chip" in shown["several"][0][0] and shown["one"] == 1 and shown["gone"] == 0
    assert "is-none" in shown["none"][0][0] and shown["none"][0][1] == "ui.label.none_of_these"
    assert shown["said"] == [
        "ui.provenance.person",
        "",
        "ui.provenance.person",
    ]  # one class keeps its own words
