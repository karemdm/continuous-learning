from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "review-edits.js")

SETUP = """
const drawn = [];
const s = {
  items: [{ id: "a", pending: false }, { id: "b", pending: false }],
  edits: new Map(),
  selectedId: "a",
  editing: false,
  shape: { render: (state) => drawn.push(state.selectedId) },
};
const change = (id, box) => { mod.recordEdit(s, id); s.edits.set(id, { bbox: box, class_id: "c1" }); };
const box = (id) => s.edits.get(id)?.bbox ?? null;
"""


@needs_node
def test_undo_and_redo_walk_each_change_of_a_suggestion_back_to_the_box_the_model_gave():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        change("a", [1]);
        change("a", [2]);
        const out = [];
        mod.undoEdit(s); out.push([box("a"), s.editing]);
        mod.undoEdit(s); out.push([box("a"), s.editing]);
        out.push(mod.undoEdit(s), mod.canRedoEdit(s));
        mod.redoEdit(s); mod.redoEdit(s); out.push([box("a"), s.editing, mod.redoEdit(s)]);
        return out;
        """,
    )
    assert shown == [[[1], True], [None, False], False, True, [[2], True, False]]


@needs_node
def test_undo_selects_the_suggestion_it_puts_back_and_a_new_change_drops_redo():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        change("a", [1]);
        change("b", [5]);
        mod.undoEdit(s);
        mod.undoEdit(s);
        const back = [s.selectedId, box("b"), drawn.length];
        change("b", [7]);
        return [back, mod.canRedoEdit(s), mod.canUndoEdit(s)];
        """,
    )
    assert shown == [["a", None, 2], False, True]


@needs_node
def test_steps_of_an_answered_suggestion_are_skipped_and_forget_clears_every_step():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        change("a", [1]);
        change("b", [5]);
        s.items[1].pending = true;
        const first = [mod.undoEdit(s), box("a")];
        change("a", [3]);
        mod.forgetEdits(s);
        return [first, mod.canUndoEdit(s), mod.undoEdit(s)];
        """,
    )
    assert shown == [[True, None], False, False]
