from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-review-state.js")

ITEMS = """
const s = mod.createReviewState({ projectId: "p", type: "detection", imageId: () => "i" });
s.items = [
  { id: "a", bbox: [0, 0, 0.5, 0.5], class_id: "c1", score: 0.9, level: "likely" },
  { id: "b", bbox: [0, 0, 0.2, 0.2], class_id: "c1", score: 0.2, level: "uncertain" },
  { id: "c", bbox: [0.1, 0.1, 0.2, 0.2], class_id: "c2", score: 0.8, level: "unlikely" },
  { id: "d", bbox: [0.3, 0.3, 0.1, 0.1], class_id: "c2", score: 0.95, level: "likely", pending: true },
  { id: "e", bbox: [0.4, 0.4, 0.1, 0.1], class_id: "c1", score: 0.7, level: "likely" },
];
"""


@needs_node
def test_a_new_review_starts_with_likely_and_uncertain_suggestions_and_no_threshold():
    shown = dom_run(
        MODULE,
        """
        const s = mod.createReviewState({ projectId: "p", type: "detection" });
        return { levels: [...s.levels], threshold: s.threshold, surface: s.surface.className,
                 items: s.items.length, selected: s.selectedId, base: typeof s.base };
        """,
    )
    assert shown == {
        "levels": ["likely", "uncertain"],
        "threshold": 0,
        "surface": "sg-surface",
        "items": 0,
        "selected": None,
        "base": "string",
    }


@needs_node
def test_only_suggestions_above_the_threshold_of_a_chosen_level_wait_and_hidden_ones_cannot_be_reached():
    shown = dom_run(
        MODULE,
        ITEMS
        + """
        s.threshold = 0.5;
        const waiting = mod.waiting(s).map((i) => i.id);
        s.hiddenIds.add("e");
        return { waiting, reachable: mod.reachable(s).map((i) => i.id), onScreen: mod.onScreen(s),
                 visibleE: mod.visible(s, s.items[4]), shownE: mod.shown(s, s.items[4]) };
        """,
    )
    assert shown["waiting"] == ["a", "e"]  # b is under the threshold, c of a level left out, d pending
    assert shown["reachable"] == ["a"]
    assert shown["onScreen"] == [{"id": "a", "bbox": [0, 0, 0.5, 0.5]}]
    assert (shown["visibleE"], shown["shownE"]) == (False, True)


@needs_node
def test_an_edit_of_the_person_wins_over_the_suggested_box_and_class():
    shown = dom_run(
        MODULE,
        ITEMS
        + """
        s.edits.set("a", { bbox: [0.1, 0.1, 0.3, 0.3], class_id: "c9" });
        s.edits.set("e", { bbox: [0.2, 0.2, 0.1, 0.1] });
        const [a, , , , e] = s.items;
        return [mod.boxOf(s, a), mod.classIdOf(s, a), mod.boxOf(s, e), mod.classIdOf(s, e),
                mod.boxOf(s, s.items[1])];
        """,
    )
    assert shown == [[0.1, 0.1, 0.3, 0.3], "c9", [0.2, 0.2, 0.1, 0.1], "c1", [0, 0, 0.2, 0.2]]


@needs_node
def test_two_boxes_are_the_same_up_to_a_rounding_and_the_smallest_box_is_six_pixels():
    shown = dom_run(
        MODULE,
        """
        return [
          mod.sameBox([0.1, 0.2, 0.3, 0.4], [0.1 + 1e-9, 0.2, 0.3, 0.4]),
          mod.sameBox([0.1, 0.2, 0.3, 0.4], [0.1001, 0.2, 0.3, 0.4]),
          mod.minW({ size: { width: 60, height: 3 } }), mod.minH({ size: { width: 60, height: 3 } }),
        ];
        """,
    )
    assert shown == [True, False, 0.1, 1]
