# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-marks.js")

SETUP = """
const quiet = () => new Proxy(function () {}, {
  get: (target, key) => (key === Symbol.toPrimitive ? () => 0 : key === "then" ? undefined : quiet()),
  apply: () => quiet(),
});
const soft = (part) => new Proxy(part, { get: (target, key) => (key in target ? target[key] : quiet()) });
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const calls = [];
const STATE = { boxes: [{ id: "b1", class_id: "c1", bbox: [0, 0, 0.5, 0.5] }], absent: [], complete: false };
const make = (over = {}) => new Proxy({
  say: (key) => key,
  hintKey: "hint",
  counts: { to_label: 3, labeled: 1 },
  copies: new Map([["i1", { name: "other.jpg", ids: new Set(["b1"]) }]]),
  queue: soft({ current: () => ({ id: "i1" }), setBoxes: () => {}, indexOfId: () => 0, itemAt: () => ({ id: "i1", boxes: 1 }), update() {} }),
  session: soft({
    state: () => STATE,
    seen: () => new Set(),
    isStaged: () => true,
    keep: () => calls.push("keep"),
    change: () => calls.push("change"),
    discard: () => { calls.push("discard"); return STATE; },
    canUndo: () => true,
    undo: () => { calls.push("undo"); return STATE; },
  }),
  review: soft({ selected: () => null, revealed: () => false, list: () => [], count: () => 0, tally: () => ({ total: 0 }), forgetUndo() {}, canUndo: () => false, active: () => false,
    undoEdit: () => false, redoEdit: () => false, canUndoEdit: () => false, brush: undefined }),
  editor: soft({
    boxes: () => STATE.boxes,
    selected: () => null,
    setBoxes: () => calls.push("setBoxes"),
    drawing: () => false,
    sam: { busy: () => false },
    deleteAll: () => { calls.push("deleteAll"); return true; },
  }),
  ...over,
}, { get: (target, key) => (key in target ? target[key] : quiet()), set: (t, k, v) => (t[k] = v, true) });
"""


@needs_node
def test_editing_a_box_and_a_mark_on_the_image_both_keep_the_copy_before_they_save():
    calls = dom_run(
        MODULE,
        SETUP
        + """
        mod.changed(make(), STATE.boxes, "move");
        mod.changeMarks(make(), { complete: true });
        return calls;
        """,
    )
    assert calls == ["keep", "change", "keep", "change"]


@needs_node
def test_undo_takes_a_copy_that_was_not_kept_away_whole_and_writes_nothing():
    calls = dom_run(
        MODULE,
        SETUP
        + """
        mod.travel(make(), true);
        return calls;
        """,
    )
    assert calls == ["discard", "setBoxes"]


@needs_node
def test_undo_and_redo_walk_the_changes_of_a_suggestion_in_correct_before_any_saved_change():
    calls = dom_run(
        MODULE,
        SETUP
        + """
        const steps = [];
        const s = make({ session: soft({ discard: () => null }), review: soft({ undoEdit: () => steps.push("undo") > 0,
          redoEdit: () => steps.push("redo") > 0, canUndo: () => false }) });
        mod.travel(s, true);
        mod.travel(s, false);
        return [steps, calls];
        """,
    )
    assert calls == [["undo", "redo"], []]


@needs_node
def test_leaving_an_image_drops_the_copies_nobody_kept_but_not_the_one_that_opens():
    shown = dom_run(
        ("components", "boxes", "box-copy.js"),
        SETUP
        + """
        const dropped = [];
        const s = make({
          copies: new Map([["i1", {}], ["i2", {}], ["i3", {}]]),
          session: { isStaged: (id) => id !== "i3", discard: (id) => dropped.push(id) },
        });
        mod.dropPendingCopies(s, "i2");
        return [dropped, [...s.copies.keys()]];
        """,
    )
    assert shown == [["i1"], ["i2", "i3"]]


@needs_node
def test_undo_while_a_polygon_is_drawn_removes_its_last_vertex():
    # the global undo took back the last saved polygon and dropped the vertices being placed
    done = dom_run(
        MODULE,
        """
        const done = [];
        const s = { shaped: true, queue: { current: () => { done.push("saved"); } },
          editor: { drawing: () => true, removeLastPoint: () => done.push("vertex") } };
        mod.travel(s, true);
        mod.travel(s, false);
        return done;
        """,
    )
    assert done == ["vertex"]


@needs_node
def test_undo_while_click_to_segment_holds_prompts_removes_the_last_prompt():
    done = dom_run(
        MODULE,
        """
        const done = [];
        const s = { shaped: true, queue: { current: () => { done.push("saved"); } },
          editor: { drawing: () => false, sam: { busy: () => true, removeLast: () => done.push("prompt") } } };
        mod.travel(s, true);
        mod.travel(s, false);
        return done;
        """,
    )
    assert done == ["prompt"]


@needs_node
def test_a_move_or_resize_says_where_the_box_is_now_and_other_changes_keep_their_short_sentence():
    found = dom_run(
        MODULE,
        """
        const s = { editor: { selected: () => ({ id: "b1" }) },
          say: (key, p) => key + (p ? " " + [p.x, p.y, p.width, p.height].join(",") : "") };
        const boxes = [{ id: "b1", bbox: [0.5, 0.25, 0.25, 0.5] }, { id: "b2", bbox: [0, 0, 1, 1] }];
        const image = { width: 400, height: 200 };
        return ["move", "resize", "delete"].map((kind) => mod.doneText(s, boxes, kind, image));
        """,
    )
    assert found == [
        "ui.boxes.done.move_at 200,50,100,100",
        "ui.boxes.done.resize_at 200,50,100,100",
        "ui.boxes.done.delete",
    ]


@needs_node
def test_delete_all_asks_first_naming_the_count_and_offers_undo_after():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.removeAllBoxes(make());
        const d = document.body.querySelector("dialog");
        const asked = [d.querySelector(".dialog-title").textContent, calls.slice()];
        d.querySelector(".dialog-foot .btn-danger").click();
        const undo = toasts.querySelectorAll("button").map((b) => b.textContent.trim());
        return [asked, calls, undo];
        """,
    )
    asked, calls, undo = shown
    assert asked == ["ui.boxes.delete_all.title", []]
    assert calls == ["deleteAll"]
    assert "ui.label.undo" in undo


@needs_node
def test_deleting_the_last_shape_of_a_complete_image_takes_the_mark_off_and_offers_no_object():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const run = (complete) => {
          const saved = [];
          let done = { ...STATE, complete };
          const s = make({
            summary: { labeled: 5, unlabeled: 7, per_class: { c1: 2 } },
            counts: { to_label: 7, labeled: 5 },
            session: soft({ state: () => done, change: (id, next) => { done = next; saved.push(next.complete); }, seen: () => new Set() }),
            editor: soft({ boxes: () => [], selected: () => null }),
            picker: { setCounts() {}, setAbsent() {} },
            progress: { update() {} },
            reviewFilter: { setCounts() {} },
          });
          toasts.replaceChildren();
          mod.changed(s, [], "delete");
          const action = toasts.querySelectorAll("button").find((b) => b.textContent.trim() === "ui.status.no_object");
          const offered = Boolean(action);
          action?.click();
          return [saved, s.summary.labeled, offered];
        };
        return [run(true), run(false)];
        """,
    )
    # Complete: the mark goes with the last shape (labeled 5 -> 4), No object marks it again (4 -> 5)
    assert shown[0] == [[False, True], 5, True]
    assert shown[1] == [[False], 5, False]


@needs_node
def test_only_the_complete_mark_moves_the_labeled_count_and_never_while_suggestions_wait():
    """The header went from 5 to 6 of 12 labeled after a first box, or while a suggestion was still pending."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const run = (waiting, complete) => {
          const seen = [];
          const s = make({
            summary: { labeled: 5, unlabeled: 7, per_class: { c1: 2 } },
            counts: { to_label: 7, labeled: 5 },
            review: soft({ tally: () => ({ total: waiting ? 1 : 0 }) }),
            picker: { setCounts: (counts) => seen.push(counts), setAbsent() {} },
            progress: { update() {} },
            reviewFilter: { setCounts() {} },
          });
          mod.recount(s, { boxes: [], complete: false, absent: [] }, { boxes: [{ class_id: "c1" }], complete, absent: [] });
          return [s.summary.labeled, s.counts, seen];
        };
        return [run(false, false), run(false, true), run(true, true)];
        """,
    )
    drawn, marked, waiting = shown
    assert drawn == [5, {"to_label": 7, "labeled": 5}, [{"c1": 3}]]
    assert marked == [6, {"to_label": 6, "labeled": 6}, [{"c1": 3}]]
    assert waiting == [5, {"to_label": 7, "labeled": 5}, [{"c1": 3}]]


@needs_node
def test_undo_goes_back_to_the_image_marked_complete_when_the_next_one_has_nothing_to_undo():
    """After Ctrl+Enter the next image has an empty history: Ctrl+Z and Undo used to do nothing."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const history = (ids) => soft({ canUndo: (id) => ids.includes(id) });
        const screen = (ids) => make({
          markedId: "done",
          session: history(ids),
          queue: soft({ current: () => ({ id: "next" }) }),
          review: soft({ canUndo: () => false, canUndoEdit: () => false, brush: undefined }),
        });
        const marked = screen(["done"]);
        const gone = screen([]);
        return [mod.undoTarget(marked), mod.undoTarget(gone), gone.markedId];
        """,
    )
    assert shown == ["done", None, None]


@needs_node
def test_mark_complete_with_only_likely_suggestions_left_asks_then_accepts_them_and_marks_the_image():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const run = (likely, total) => {
          const accepted = [];
          let open = total;
          const s = make({
            autoAdvance: false,
            review: soft({
              selected: () => null, list: () => [], count: () => 0, active: () => false, canUndo: () => false,
              tally: () => ({ shown: open, total: open }),
              acceptable: () => Math.min(likely, open),
              acceptAll: () => { accepted.push(open); const n = open; open = 0; return n; },
              settled: async () => {},
            }),
          });
          mod.toggleComplete(s);
          return { s, accepted };
        };
        const mixed = run(1, 2);
        const toast = toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim());
        const noDialog = document.body.querySelector("dialog") === null;
        const likely = run(2, 2);
        const d = document.body.querySelector("dialog");
        const asked = [d.querySelector(".dialog-title").textContent, calls.slice()];
        d.querySelector(".dialog-foot .btn-primary").click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        return [toast, noDialog, mixed.accepted, asked, likely.accepted, calls];
        """,
    )
    toast, no_dialog, mixed, asked, accepted, calls = shown
    assert toast == ["ui.boxes.complete.pending.shown"] and no_dialog and mixed == []
    assert asked == ["ui.boxes.complete.rest.title", []]
    assert accepted == [2] and "change" in calls


@needs_node
def test_a_settled_conflict_reads_the_counts_again_for_what_the_other_tab_changed():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make({ summaryTimer: null });
        mod.showKept(s, "i1");
        const timer = s.summaryTimer;
        window.clearTimeout(timer);
        return { scheduled: timer !== null && typeof timer !== "function" };
        """,
    )
    assert shown == {"scheduled": True}


@needs_node
def test_the_conflict_says_what_each_tab_changed_and_keeping_both_hands_both_states_over():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const said = [];
        const kept = [];
        const box = (id, class_id) => ({ id, class_id, bbox: [0, 0, 0.1, 0.1] });
        const base = { rev: 3, complete: false, absent: [], boxes: [box("a", "c45"), box("b", "c50")] };
        const theirs = { ...base, rev: 4, boxes: [box("a", "c45")] };
        const mine = { ...base, boxes: [box("b", "c50")] };
        const s = make({
          say: (key, params) => (said.push([key, params]), key),
          byId: new Map([["c45", { name: "car" }], ["c50", { name: "bus" }]]),
          session: soft({ state: () => STATE, seen: () => new Set(), keepBoth: (id, t, m, b) => kept.push([t.rev, m.boxes.map((item) => item.id), b.rev]) }),
        });
        mod.askConflict(s, "i1", theirs, mine, base);
        const body = said.find(([key]) => key === "ui.boxes.conflict.body")[1];
        const buttons = [...document.querySelectorAll(".dialog-foot .btn")].map((b) => b.textContent);
        document.querySelector(".dialog-foot .btn-primary").click();
        return { body, buttons, kept };
        """,
    )
    assert shown == {
        "body": {"theirs": "ui.boxes.conflict.removed", "mine": "ui.boxes.conflict.removed"},
        "buttons": [
            "ui.boxes.conflict.keep_theirs",
            "ui.boxes.conflict.keep_mine",
            "ui.boxes.conflict.keep_both",
        ],
        "kept": [[4, ["b"], 3]],  # the session puts both changes together
    }


@needs_node
def test_coming_back_draws_what_another_tab_saved_unless_a_change_of_this_tab_waits():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const read = [];
        const shown = { ...STATE, rev: 2 };
        const run = async (pending, rev) => {
          const s = make({
            session: soft({ state: () => shown, pending: () => pending, isStaged: () => false, latest: async () => ({ rev }) }),
            review: soft({ refresh: async (id) => read.push(id) }),
          });
          await mod.readCurrentAgain(s);
        };
        await run(false, 3);
        await run(true, 3);
        await run(false, 2);
        return read;
        """,
    )
    assert shown == ["i1"]
