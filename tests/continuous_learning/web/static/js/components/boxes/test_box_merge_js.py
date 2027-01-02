# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.page_helpers import needs_node, node_run

MODULE = ("components", "boxes", "box-merge.js")

STATES = """
const box = (id, class_id, x = 0.1) => ({ id, class_id, bbox: [x, 0.1, 0.2, 0.2], source: "human" });
const base = { rev: 3, complete: false, absent: [], boxes: [box("a", "c45"), box("b", "c50"), box("c", "c45"), box("d", "c1")] };
"""


@needs_node
def test_two_tabs_that_removed_different_boxes_keep_both_removals():
    shown = node_run(
        MODULE,
        STATES
        + """
        const theirs = { ...base, rev: 4, boxes: base.boxes.filter((item) => item.id !== "b") };
        const mine = { ...base, boxes: base.boxes.filter((item) => item.id !== "a") };
        const merged = mod.mergeStates(base, mine, theirs);
        return { ids: merged.boxes.map((item) => item.id), rev: merged.rev, theirs: mod.changesOf(base, theirs).removed.map((item) => item.class_id) };
        """,
    )
    assert shown == {"ids": ["c", "d"], "rev": 4, "theirs": ["c50"]}


@needs_node
def test_the_change_of_this_tab_wins_on_its_boxes_and_marks_and_the_rest_stays_as_the_other_tab_saved_it():
    shown = node_run(
        MODULE,
        STATES
        + """
        const theirs = { ...base, rev: 4, boxes: [box("a", "c45", 0.5), box("c", "c45"), box("d", "c1"), box("e", "c1")] };
        const mine = { ...base, complete: true, boxes: [box("a", "c45"), box("b", "c50", 0.3), box("c", "c9"), box("f", "c1")] };
        const merged = mod.mergeStates(base, mine, theirs);
        const change = mod.changesOf(base, mine);
        return {
          boxes: merged.boxes.map((item) => [item.id, item.class_id, item.bbox[0]]),
          complete: merged.complete,
          change: [change.added.length, change.removed.length, change.changed.length, change.marks],
        };
        """,
    )
    assert shown == {
        # a: theirs moved it, this tab left it; c: this tab changed its class; d removed here; b changed here
        # though the other tab removed it, so it comes back; e and f added on each side
        "boxes": [["a", "c45", 0.5], ["c", "c9", 0.1], ["e", "c1", 0.1], ["f", "c1", 0.1], ["b", "c50", 0.3]],
        "complete": True,
        "change": [1, 1, 2, 1],
    }


@needs_node
def test_a_box_both_tabs_added_with_the_same_id_is_kept_under_a_new_id():
    shown = node_run(
        MODULE,
        STATES
        + """
        const theirs = { ...base, rev: 4, boxes: [...base.boxes, box("o5", "c1", 0.6)] };
        const drawn = { ...base, boxes: [...base.boxes, box("o5", "c45", 0.3)] };
        const mine = { ...drawn, boxes: [...drawn.boxes, box("o6", "c50", 0.4)] };
        const renamed = mod.renamedIds(base, [drawn, mine], theirs, ["o7"]);
        const merged = [drawn, mine].map((state) => mod.mergeStates(base, state, theirs, renamed));
        return {
          renamed: [...renamed],
          boxes: merged.map((state) => state.boxes.slice(4).map((item) => [item.id, item.class_id])),
          alone: mod.mergeStates(base, mine, theirs).boxes.slice(4).map((item) => item.id),
        };
        """,
    )
    assert shown == {
        "renamed": [["o5", "o8"]],  # o7 was used before in this tab; o6 is free on the server
        "boxes": [[["o5", "c1"], ["o8", "c45"]], [["o5", "c1"], ["o8", "c45"], ["o6", "c50"]]],
        "alone": ["o5", "o7", "o6"],
    }
