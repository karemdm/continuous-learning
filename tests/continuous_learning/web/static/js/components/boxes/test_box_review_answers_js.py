from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-review-answers.js")

SETUP = """
const item = { id: "a", bbox: [0.1, 0.1, 0.4, 0.4], class_id: "c1", level: "likely" };
const s = { edits: new Map() };
const op = (reject) => mod.BOX_SHAPE.operation(s, item, reject);
"""


@needs_node
def test_rejecting_sends_only_the_id_and_the_reject_action_whatever_was_edited():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        s.edits.set("a", { class_id: "c2", bbox: [0.5, 0.5, 0.1, 0.1] });
        return op(true);
        """,
    )
    assert shown == {"id": "a", "action": "reject"}


@needs_node
def test_accepting_an_untouched_box_sends_a_plain_accept():
    assert dom_run(
        MODULE,
        SETUP
        + "return [op(false), (s.edits.set('a', { class_id: 'c1', bbox: [...item.bbox] }), op(false))];",
    ) == [
        {"id": "a", "action": "accept"},
        {"id": "a", "action": "accept"},
    ]


@needs_node
def test_a_reclassified_box_is_a_correct_with_the_new_class_and_a_moved_one_carries_its_box():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        s.edits.set("a", { class_id: "c2", bbox: [...item.bbox] });
        const reclassified = op(false);
        s.edits.set("a", { class_id: "c1", bbox: [0.2, 0.2, 0.4, 0.4] });
        const moved = op(false);
        s.edits.set("a", { class_id: "c2", bbox: [0.2, 0.2, 0.4, 0.4] });
        return { reclassified, moved, both: op(false) };
        """,
    )
    assert shown["reclassified"] == {"id": "a", "action": "correct", "class_id": "c2"}
    assert shown["moved"] == {"id": "a", "action": "accept", "bbox": [0.2, 0.2, 0.4, 0.4]}
    assert shown["both"] == {"id": "a", "action": "correct", "class_id": "c2", "bbox": [0.2, 0.2, 0.4, 0.4]}


@needs_node
def test_the_adapter_names_its_answer_list_and_the_keys_of_every_text_it_says():
    shown = dom_run(
        MODULE,
        """
        const shape = mod.BOX_SHAPE;
        return { key: shape.key, frozen: Object.isFrozen(shape), words: shape.words, notice: shape.notice,
                 functions: ["render", "describe", "waiting", "reachable", "classIdOf", "operation"]
                   .map((name) => typeof shape[name]) };
        """,
    )
    assert shown["key"] == "boxes" and shown["frozen"] is True
    assert shown["functions"] == ["function"] * 6
    assert shown["notice"] == {"group": "review-notice"}
    assert shown["words"]["accepted"] == "ui.review.accepted"
    assert shown["words"]["conflict"] == "ui.boxreview.conflict"
    assert set(shown["words"]) == {
        "accepted",
        "rejected",
        "corrected",
        "next",
        "changed",
        "conflict",
        "acceptedAll",
        "acceptedAllDone",
    }
