# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-strip.js")

SETUP = """
const CAT = { id: "c1", name: "cat", color: "#ff0000" };
const make = (extra = {}) => ({
  say: (key, params) => key,
  shaped: false,
  hintKey: "hint_boxes",
  byId: new Map([["c1", CAT]]),
  ...extra,
});
const brushOf = (over = {}) => {
  const log = [];
  return {
    log,
    tool: () => "brush",
    size: () => 20,
    reduced: () => false,
    touched: () => false,
    setTool: (name) => log.push(["tool", name]),
    setSize: (size) => log.push(["size", size]),
    restore: () => log.push(["restore"]),
    ...over,
  };
};
"""


@needs_node
def test_the_state_of_an_image_uses_the_words_of_the_labeled_filters():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        return [
          mod.imageState(s, { complete: true, boxes: [{ id: "b1" }] }),
          mod.imageState(s, { complete: true, boxes: [] }),
          mod.imageState(s, { complete: false, boxes: [{ id: "b1" }] }),
          mod.imageState(make({ shaped: true }), { complete: false, boxes: [{ id: "b1" }] }),
          mod.imageState(s, { complete: false, boxes: [] }),
        ];
        """,
    )
    assert shown == [
        {"key": "ui.boxes.state.complete", "icon": "check"},
        {"key": "ui.status.no_object", "icon": "check"},
        {"key": "ui.boxes.state.boxes", "icon": "box"},
        {"key": "ui.boxes.state.boxes", "icon": "polygon"},
        {"key": "ui.boxes.state.not_labeled", "icon": "question"},
    ]


@needs_node
def test_the_first_box_hint_is_shown_until_it_was_seen_and_has_a_short_form():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        const long = mod.firstBoxHint(s, CAT);
        const short = mod.firstBoxHint(s, undefined, true);
        const shaped = mod.firstBoxHint(make({ shaped: true }), CAT, true);
        localStorage.setItem("cl.hint_boxes", "seen");
        return {
          long: [long.className, long.textContent],
          short: [short.className, short.textContent],
          shaped,
          seen: mod.firstBoxHint(s, CAT),
        };
        """,
    )
    # a segmentation type has no hint in the strip: the band under the image tells the keys of the tool
    assert shown["shaped"] is None
    assert shown["long"] == ["muted current-how", "ui.boxes.hint"]
    assert shown["short"] == ["muted current-how current-first", "ui.boxes.hint_first"]
    assert shown["seen"] is None


@needs_node
def test_the_keys_line_of_the_image_follows_the_mode():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const lines = [false, true].map((active) => {
          const s = make({ canvasKeys: document.createElement("p"), review: { active: () => active } });
          mod.paintCanvasKeys(s);
          return s.canvasKeys.textContent;
        });
        mod.paintCanvasKeys(make({ review: { active: () => true } }));
        // the line is first written while the screen is built, before the review exists
        const early = make({ canvasKeys: document.createElement("p"), review: null });
        mod.paintCanvasKeys(early);
        lines.push(early.canvasKeys.textContent);
        // painting with the pen has its own keys, but only in a segmentation type
        for (const shaped of [true, false]) {
          const pen = make({ shaped, canvasKeys: document.createElement("p"), review: null,
            editor: { brush: { active: () => true } } });
          mod.paintCanvasKeys(pen);
          lines.push(pen.canvasKeys.textContent);
        }
        return lines;
        """,
    )
    assert shown == [
        "ui.boxes.canvas_keys",
        "ui.boxes.review_keys",
        "ui.boxes.canvas_keys",
        "ui.shapes.pen_keys",
        "ui.boxes.canvas_keys",
    ]


@needs_node
def test_the_check_note_appears_for_a_flagged_box_and_goes_when_it_is_gone():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const note = document.createElement("div");
        note.hidden = true;
        const s = { q: () => note };
        mod.paintCheckNote(s, { check: true });
        const on = [note.hidden, note.dataset.kind, note.textContent];
        mod.paintCheckNote(s, null);
        const off = [note.hidden, note.dataset.kind];
        note.hidden = false;
        mod.paintCheckNote(s, null);  // a note of someone else is left alone
        return { on, off, other: note.hidden };
        """,
    )
    assert shown["on"] == [False, "check", "ui.boxreview.check_note"]
    assert shown["off"] == [True, None]
    assert shown["other"] is False


@needs_node
def test_the_brush_tools_follow_the_brush_and_call_it_when_pressed():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const brush = brushOf({ touched: () => true });
        const tools = mod.fixTools({ review: { brush: () => brush } });
        const buttons = tools.querySelectorAll("[data-fix]");
        buttons.find((b) => b.getAttribute("data-fix") === "eraser").click();
        buttons.find((b) => b.getAttribute("data-fix") === "restore").click();
        const slider = tools.querySelector("input");
        slider.value = "0";
        slider.dispatchEvent(new Event("input"));
        return {
          fix: buttons.map((b) => [b.getAttribute("data-fix"), b.getAttribute("aria-pressed"), b.disabled]),
          sizeText: tools.querySelector(".fix-size-value").textContent,
          reduced: tools.querySelectorAll(".fix-reduced").length,
          log: brush.log.map((entry) => entry[0] + (entry[1] === undefined ? "" : `:${typeof entry[1]}`)),
        };
        """,
    )
    assert shown["fix"] == [
        ["brush", "true", False],
        ["eraser", "false", False],
        ["restore", None, False],
    ]
    assert shown["sizeText"] == "ui.brush.size_value"
    assert shown["reduced"] == 0
    assert shown["log"] == ["tool:string", "restore", "size:number"]


@needs_node
def test_the_restore_button_is_off_until_the_brush_touched_the_pixels():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tools = mod.fixTools({ review: { brush: () => brushOf({ reduced: () => true }) } });
        return {
          restore: tools.querySelector('[data-fix="restore"]').disabled,
          reduced: tools.querySelector(".fix-reduced").textContent,
        };
        """,
    )
    assert shown == {"restore": True, "reduced": "ui.brush.reduced"}


@needs_node
def test_the_strip_of_a_suggested_box_has_its_place_chip_and_three_answers():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const set = [];
        const review = {
          look: () => ({ classId: "c1" }),
          editing: () => false,
          index: () => 0,
          count: () => 3,
          setEditing: (on) => set.push(on),
        };
        const parts = mod.reviewStrip(make({ review }), { level: "likely", kind: "box" });
        const answers = parts[2];
        const buttons = answers.querySelectorAll("button");
        buttons[1].click();
        return {
          count: parts.length,
          place: parts[0].textContent,
          answers: buttons.map((b) => [b.textContent, b.className]),
          correct: buttons[1].getAttribute("aria-pressed"),
          hint: parts[3].textContent,
          set,
        };
        """,
    )
    assert shown["count"] == 4
    assert shown["place"] == "ui.boxreview.position"
    assert shown["answers"] == [
        ["ui.review.accept", "btn btn-primary"],
        ["ui.boxreview.correct", "btn btn-secondary"],
        ["ui.review.reject", "btn btn-secondary"],
    ]
    assert shown["correct"] == "false"
    assert shown["hint"] == "ui.boxreview.hint"
    assert shown["set"] == [True]


@needs_node
def test_an_image_kept_to_measure_shows_a_warning_chip_and_a_button_to_show_the_suggestions():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const image = { id: "i1", reference: { seen: false } };
        const hidden = { revealed: () => false };
        const shownAlready = { revealed: () => true };
        const pieces = mod.heldPieces(make({ includeHeld: true, review: hidden }), image);
        const seenImage = { id: "i2", reference: { seen: true } };
        const revealed = mod.heldPieces(make({ includeHeld: true, review: shownAlready }), image);
        return {
          pieces: pieces.map((p) => [p.localName, p.className, p.textContent]),
          chipTitle: pieces[0].title,
          revealed: revealed.length,
          notHeld: [
            mod.heldPieces(make({ includeHeld: false, review: hidden }), image),
            mod.heldPieces(make({ includeHeld: true, review: hidden }), seenImage),
            mod.heldPieces(make({ includeHeld: true, review: hidden }), null),
          ],
        };
        """,
    )
    assert shown["pieces"] == [
        ["span", "chip chip-warn held-chip", "ui.boxreview.held_chip"],
        ["span", "muted held-text", "ui.boxreview.held_note"],
        ["button", "btn btn-secondary btn-sm held-show", "ui.boxreview.show_held"],
    ]
    assert shown["chipTitle"] == "ui.boxreview.held_strip"
    assert shown["revealed"] == 1
    assert shown["notHeld"] == [None, None, None]


@needs_node
def test_rejected_boxes_are_grouped_by_class_with_the_newest_model_and_forgotten_ones_left_out():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const rows = [
          { class_id: "c1", model: 1, at: "2026-01-01" },
          { class_id: "c1", model: 2, at: "2026-02-01" },
          { class_id: "c1", model: 3, at: "2026-03-01", forgotten_at: "2026-03-02" },
          { class_id: "gone", model: 1, at: "2026-01-01" },
        ];
        return {
          rows: mod.rejectedRows(make(), { rejected: rows }).map((r) => [r.item.name, r.model, r.at,
            r.count]),
          empty: [mod.rejectedRows(make(), null), mod.rejectedRows(make(), {})],
        };
        """,
    )
    assert shown["rows"] == [["cat", 2, "2026-02-01", 2]]
    assert shown["empty"] == [[], []]


@needs_node
def test_the_strip_says_nothing_until_the_label_of_the_image_is_read():
    shown = dom_run(
        MODULE,
        """
        const quiet = () => new Proxy(function () {}, {
          get: (target, key) => (key === Symbol.toPrimitive ? () => 0 : key === "then" ? undefined : quiet()),
          apply: () => quiet(),
        });
        const soft = (part) => new Proxy(part, { get: (target, key) => (key in target ? target[key] : quiet()) });
        const holder = document.createElement("div");
        const nodes = new Map();
        const q = (selector) => (selector === "#label-current" ? holder : nodes.get(selector) ?? nodes.set(selector, document.createElement("button")).get(selector));
        let state = null;
        const image = { id: "i1", name: "a.jpg", width: 5120, height: 3840 };
        const s = soft({
          q, say: (key, params) => (params ? `${key}:${params.count}` : key), shaped: false, hintKey: "hint", byId: new Map(), copies: new Map(),
          queue: soft({ current: () => image, index: () => 0, state: () => ({ total: 1 }) }),
          session: soft({ state: () => state, canRedo: () => false, isStaged: () => false }),
          editor: soft({ selected: () => null, selectedIds: () => [] }),
          shapes: { count: () => 0 },
          review: soft({ selected: () => null, active: () => false, revealed: () => true, canRedoEdit: () => false }),
          info: { update: (facts) => counts.push(facts.boxes) },
          filter: "labeled",
        });
        const counts = [];
        mod.paintStrip(s);
        const reading = holder.textContent;
        state = { boxes: [], complete: false, absent: [] };
        mod.paintStrip(s);
        return { reading, read: holder.querySelector(".box-state").textContent, counts };
        """,
    )
    # the Info tab says nothing either until the label is read
    assert shown == {"reading": "", "read": "ui.boxes.state.not_labeled", "counts": ["", "ui.boxes.count:0"]}
