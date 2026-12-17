import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "review-api.js")
SHAPES = STATIC_DIR.joinpath("js", "components", "shapes")
DERIVED_URL = json.dumps(SHAPES.joinpath("review-derived.js").as_uri())
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

SETUP = (
    """
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const requests = [];
const TEXTS = {
  "ui.maskreview.describe": "Suggestion, {name}, {level}, {kind} {index} of {total}.",
  "ui.maskreview.kind.mask": "mask", "ui.maskreview.kind.region": "region",
  "ui.learn.level.likely": "Likely", "ui.learn.level.uncertain": "Uncertain",
};
globalThis.fetch = async (url, init = {}) => {
  if (url.startsWith("/api/i18n/")) { return { ok: true, status: 200, json: async () => TEXTS }; }
  requests.push({ url, body: init.body ? JSON.parse(init.body) : null });
  return { ok: true, status: 200, json: async () => ({ rev: 2 }), headers: new Headers() };
};
await (await import("""
    + I18N_URL
    + """)).setLanguage("en", false);
const derived = await import("""
    + DERIVED_URL
    + """);
const log = { changed: 0, rendered: [], said: [], picks: [], loads: [], cleared: 0, forgot: [],
  saved: [], restored: [], hidden: 0, undos: [] };
const shape = {
  key: "masks", render: (s) => log.rendered.push(s.selectedId), describe: (s, item) => `d ${item.id}`,
  waiting: derived.waiting, reachable: derived.reachable, classIdOf: derived.classIdOf,
  operation: (s, item, reject) => ({ id: item.id, action: reject ? "reject" : "accept" }),
  words: { accepted: "w.accepted", rejected: "w.rejected", corrected: "w.corrected", next: "w.next",
    acceptedAll: "w.all", acceptedAllDone: "w.all_done", changed: "w.changed", conflict: "w.conflict" },
  notice: {},
};
const names = { c1: { id: "c1", name: "Snow", color: "#ff0000" }, c2: { id: "c2", name: "Rock",
  color: "#0000ff" } };
const it = (id, bbox = [0, 0, 1, 1], extra = {}) => ({ id, bbox, class_id: "c1", level: "likely",
  kind: "mask", score: 0.5, ...extra });
const make = (items, over = {}) => {
  const host = document.createElement("div");
  const surface = document.createElement("div");
  surface.rect = { left: 0, top: 0, right: 100, bottom: 100, width: 100, height: 100 };
  const s = {
    base: "/api/projects/p1/types/masks", shape, items, edits: new Map(), hiddenIds: new Set(),
      revealed: new Set(),
    undoable: new Set(), chains: new Map(), isolatedClass: null, hoverId: null, selectedId: null,
      editing: false,
    found: { provides_scores: true, run: "run1" }, threshold: 0, levels: new Set(["likely", "uncertain"]),
    size: { width: 1, height: 1 }, host, surface, classOf: (id) => names[id] ?? null, imageId: () => "img1",
    announce: (text) => log.said.push(text), onPick: (id) => log.picks.push(id),
      onSaved: (id) => log.saved.push(id),
    onChanged() {}, onChange: () => { log.changed += 1; },
    reader: { load: async (id, held) => { log.loads.push([id, held]); return s.reading ?? null; },
      clear: () => { log.cleared += 1; }, forget: (id) => log.forgot.push(id) },
    session: { flush: async () => {}, state: () => ({ rev: 1 }), load: async () => ({ rev: 1 }),
      adopt: (id, out) => out },
    fix: { restore: (item) => { log.restored.push(item.id); return Boolean(item.touchedFlag); },
      hideRing() { log.hidden += 1; },
      undo: (item) => { log.undos.push(item.id); return true; }, touched: (item) => Boolean(item.touchedFlag),
      reduced: (item) => Boolean(item?.reducedFlag), tool: () => "brush", setTool: () => {}, size: () => 20,
      setSize: () => {}, resize: () => {} },
    ...over,
  };
  return s;
};
const view = (s) => mod.reviewViewApi(s);
const answers = (s) => mod.reviewAnswerApi(s);
const edits = (s) => mod.reviewEditApi(s);
const ids = (list) => list.map((item) => item.id);
"""
)


@needs_node
def test_open_reads_the_suggestions_of_the_image_and_selects_the_first_one_that_can_be_reached():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([], { hiddenIds: new Set(["a"]) });
s.reading = { has_suggestion: true, provides_scores: true, masks: [it("a"), it("b"), it("c")] };
await view(s).open("img1");
return [log.loads, ids(s.items), s.selectedId, log.said];
""",
    )
    assert found == [[["img1", False]], ["a", "b", "c"], "b", ["d b"]]


@needs_node
def test_reveal_marks_the_image_and_opens_it_with_its_reference_while_prefetch_and_forget_use_the_reader():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([]);
s.reader.load = async (id, held) => { log.loads.push([id, held]); return null; };
const api = view(s);
const before = api.revealed("img1");
await api.reveal("img1");
api.prefetch("img2");
api.forgetAll();
return [before, api.revealed("img1"), api.revealed("img2"), log.loads, log.cleared];
""",
    )
    assert found == [False, True, False, [["img1", True], ["img2", None]], 1]


@needs_node
def test_has_at_and_pick_at_follow_the_suggestions_under_a_point_and_tell_the_screen():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("big", [0, 0, 1, 1]), it("small", [0.2, 0.2, 0.2, 0.2])]);
const api = view(s);
const hit = [api.hasAt({ x: 0.3, y: 0.3 }), api.hasAt({ x: 3, y: 3 })];
api.pickAt({ x: 3, y: 3 });
const none = [s.selectedId, log.picks.slice()];
api.pickAt({ x: 0.3, y: 0.3 });
const first = [s.selectedId, log.picks.slice()];
api.pickAt({ x: 0.3, y: 0.3 });
const second = [s.selectedId, log.picks.slice()];
return [hit, none, first, second, log.said];
""",
    )
    assert found == [
        [True, False],
        [None, []],
        ["small", ["small"]],
        ["big", ["small", "big"]],
        ["d small", "d big"],
    ]


@needs_node
def test_clear_forgets_the_suggestions_the_selection_and_every_edit_then_draws():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a")], { selectedId: "a", editing: true });
s.edits.set("a", "c2");
s.found = { run: "r" };
view(s).clear();
return [s.found, s.items, s.edits.size, s.editing, s.selectedId];
""",
    )
    assert found == [None, [], 0, False, None]


@needs_node
def test_the_image_the_zoom_and_the_peek_are_kept_for_the_screen():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([]);
const api = view(s);
api.setImage(640, 480);
api.setZoom(2.5);
api.setPeek(true);
const on = s.host.classList.contains("is-peek");
api.setPeek(false);
return [s.size, s.host.style.getPropertyValue("--zoom"), on, s.host.classList.contains("is-peek")];
""",
    )
    assert found == [{"width": 640, "height": 480}, "2.5", True, False]


@needs_node
def test_the_threshold_hides_low_scores_and_moves_a_selection_that_is_no_longer_reachable():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", undefined, { score: 0.2 }), it("b", undefined, { score: 0.9 }), it("c",
  undefined, { score: 0.6 })],
  { selectedId: "a", editing: true });
const api = view(s);
api.setThreshold(0.5);
const moved = [s.threshold, s.selectedId, s.editing];
s.selectedId = "c";
api.setThreshold(0.55);
const kept = [s.selectedId];
api.setThreshold(0.95);
return [moved, kept, s.selectedId, log.changed];
""",
    )
    assert found == [[0.5, "b", False], ["c"], None, 3]


@needs_node
def test_the_levels_shown_follow_the_toggles_and_move_a_selection_that_is_hidden():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", undefined, { level: "uncertain" }), it("b"), it("c", undefined,
  { level: "uncertain" })],
  { selectedId: "a" });
const api = view(s);
const levels = new Set(["likely"]);
api.setLevels(levels);
levels.add("uncertain");
return [[...s.levels], s.selectedId, api.tally()];
""",
    )
    assert found == [["likely"], "b", {"shown": 1, "total": 3}]


@needs_node
def test_scores_and_the_tally_count_only_suggestions_that_are_not_on_their_way():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", undefined, { score: 0.9 }), it("b", undefined, { score: 0.1, pending: true }),
  it("c", undefined, { score: 0.3 }), it("d", undefined, { level: "uncertain" })], { threshold: 0.4 });
s.items[3].score = undefined;
const api = view(s);
return [api.scores(), api.tally(), api.scored(), view(make([],
  { found: { provides_scores: false } })).scored()];
""",
    )
    assert found == [[0, 0.3, 0.9], {"shown": 1, "total": 3}, True, False]


@needs_node
def test_count_index_and_selected_follow_the_suggestions_still_waiting():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b", undefined, { pending: true }), it("c")], { selectedId: "c" });
const api = answers(s);
const now = [api.count(), api.index(), api.selected().id, api.active(), api.acceptable()];
s.selectedId = "b";
return [now, api.selected(), api.active(), api.index()];
""",
    )
    assert found == [[2, 1, "c", True, 2], None, False, -1]


@needs_node
def test_look_gives_the_name_colour_level_and_text_of_a_suggestion_or_its_id_when_the_class_is_unknown():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b", undefined, { class_id: "gone" })]);
s.edits.set("a", "c2");
const api = answers(s);
return [api.look(s.items[0]), api.look(s.items[1])];
""",
    )
    assert found[0] == {
        "name": "Rock",
        "color": "#0000ff",
        "level": "likely",
        "text": "Suggestion, Rock, Likely, mask 1 of 2.",
        "classId": "c2",
    }
    assert found[1] == {
        "name": "gone",
        "color": None,
        "level": "likely",
        "text": "Suggestion, gone, Likely, mask 2 of 2.",
        "classId": "gone",
    }


@needs_node
def test_walk_cycles_through_the_reachable_suggestions_and_selects_each_one():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b"), it("c")], { selectedId: "a" });
s.hiddenIds.add("b");
const api = answers(s);
const forward = [api.walk(1), s.selectedId];
api.walk(1);
const wrapped = s.selectedId;
api.walk(-1);
const back = s.selectedId;
const empty = make([]);
return [forward, wrapped, back, answers(empty).walk(1), log.said];
""",
    )
    assert found == [[True, "c"], "a", "c", False, ["d c", "d a", "d c"]]


@needs_node
def test_at_edge_tells_when_the_selection_is_at_the_first_or_the_last_reachable_suggestion():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b"), it("c")], { selectedId: "a" });
const api = answers(s);
const first = [api.atEdge(-1), api.atEdge(1)];
s.selectedId = "c";
const last = [api.atEdge(-1), api.atEdge(1)];
s.selectedId = null;
return [first, last, [api.atEdge(-1), api.atEdge(1)]];
""",
    )
    assert found == [[True, False], [False, True], [False, False]]


@needs_node
def test_select_goes_through_the_shared_review_and_a_changed_suggestion_opens_in_correct_mode():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b")], { selectedId: "a" });
s.edits.set("b", "c2");
const api = answers(s);
api.select("b", true);
return [s.selectedId, s.editing, api.editing(), log.said];
""",
    )
    assert found == ["b", True, True, ["d b"]]


@needs_node
def test_set_editing_needs_a_selected_suggestion_and_turning_it_off_gives_back_the_model_pixels():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", undefined, { touchedFlag: true })]);
const api = answers(s);
api.setEditing(true);
const none = [api.editing(), log.rendered.length];
s.selectedId = "a";
api.setEditing(true);
s.edits.set("a", "c2");
const on = [api.editing(), s.edits.size];
api.setEditing(false);
return [none, on, api.editing(), s.edits.size, log.restored, log.hidden];
""",
    )
    assert found == [[False, 0], [True, 1], False, 0, ["a"], 1]


@needs_node
def test_the_brush_of_correct_works_only_on_the_selected_suggestion_while_editing():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", undefined, { touchedFlag: true, reducedFlag: true }), it("b", undefined,
  { pending: true })],
  { selectedId: "a", editing: true });
for (const item of s.items) { item.set = new Uint8Array(1); }
const brush = answers(s).brush();
const on = [brush.undoStroke(), brush.touched(), brush.reduced(), brush.tool(), brush.size()];
s.editing = false;
const off = brush.undoStroke();
brush.restore();
s.selectedId = "b";
return [on, off, brush.touched(), brush.reduced(), log.undos, log.restored, log.said];
""",
    )
    assert found == [
        [True, True, True, "brush", 20],
        False,
        False,
        False,
        ["a"],
        ["a"],
        ["ui.maskreview.fix.restored"],
    ]


@needs_node
def test_accept_and_reject_answer_the_selected_suggestion_and_move_on():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b"), it("c")], { selectedId: "a" });
const api = answers(s);
const accepted = api.accept();
await tick(); await tick();
const afterAccept = [s.selectedId, ids(s.items)];
const rejected = api.reject();
await tick(); await tick();
return [accepted, rejected, afterAccept, ids(s.items), requests.map((r) => r.body.ops)];
""",
    )
    assert found == [
        True,
        True,
        ["b", ["b", "c"]],
        ["c"],
        [[{"id": "a", "action": "accept"}], [{"id": "b", "action": "reject"}]],
    ]


@needs_node
def test_reject_one_answers_the_named_suggestion_only_when_it_is_waiting():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b", undefined, { pending: true })], { selectedId: "a" });
const api = answers(s);
const missing = api.rejectOne("zzz");
const busy = api.rejectOne("b");
const done = api.rejectOne("a");
await tick(); await tick();
return [missing, busy, done, requests.map((r) => r.body.ops)];
""",
    )
    assert found == [False, False, True, [[{"id": "a", "action": "reject"}]]]


@needs_node
def test_the_list_gives_the_waiting_suggestions_with_their_class_box_and_whether_they_were_edited():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", [0.1, 0.2, 0.3, 0.4]), it("b", undefined, { pending: true }), it("c", undefined,
  { kind: "region", level: "uncertain" })]);
s.edits.set("a", "c2");
return answers(s).list();
""",
    )
    assert found == [
        {
            "id": "a",
            "class_id": "c2",
            "bbox": [0.1, 0.2, 0.3, 0.4],
            "level": "likely",
            "kind": "mask",
            "edited": True,
        },
        {
            "id": "c",
            "class_id": "c1",
            "bbox": [0, 0, 1, 1],
            "level": "uncertain",
            "kind": "region",
            "edited": False,
        },
    ]


@needs_node
def test_accept_region_answers_the_first_region_that_is_shown_and_does_nothing_without_one():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("r1", undefined, { kind: "region" }), it("r2", undefined, { kind: "region" })]);
s.hiddenIds.add("r1");
const api = answers(s);
const done = api.acceptRegion();
await tick(); await tick();
const noRegion = answers(make([it("a")])).acceptRegion();
return [done, requests.map((r) => r.body.ops), noRegion];
""",
    )
    assert found == [True, [[{"id": "r2", "action": "accept"}]], False]


@needs_node
def test_accept_all_sends_every_likely_suggestion_in_one_batch():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b", undefined, { level: "uncertain" }), it("c")], { selectedId: "a" });
const api = answers(s);
const sent = api.acceptAll();
await tick(); await tick();
return [sent, requests[0].body.batch, requests[0].body.ops.map((op) => op.id), ids(s.items)];
""",
    )
    assert found == [2, True, ["a", "c"], ["b"]]


@needs_node
def test_set_hidden_keeps_the_filter_and_moves_a_selection_that_was_put_aside():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b"), it("c")], { selectedId: "a" });
const api = edits(s);
api.setHidden(["a"], "c2");
const moved = [[...s.hiddenIds], s.isolatedClass, s.selectedId, s.editing];
api.setHidden([], null);
return [moved, [...s.hiddenIds], s.isolatedClass, s.selectedId];
""",
    )
    assert found == [[["a"], "c2", "b", False], [], None, "b"]


@needs_node
def test_set_hover_marks_the_suggestion_on_the_surface_and_describe_one_reads_its_text():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a")]);
const box = document.createElement("div");
box.setAttribute("data-sg", "a");
s.surface.append(box);
const api = edits(s);
api.setHover("a");
const on = [s.hoverId, box.classList.contains("is-hovered")];
api.setHover(null);
return [on, box.classList.contains("is-hovered"), api.describeOne("a"), api.describeOne("zzz")];
""",
    )
    assert found == [["a", True], False, "Suggestion, Snow, Likely, mask 1 of 1.", ""]


@needs_node
def test_set_class_records_the_choice_for_the_selected_suggestion_and_opens_correct_mode():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a")], { selectedId: "a" });
const api = Object.assign(edits(s), answers(s));
api.setClass("c2");
const first = [[...s.edits], s.editing];
s.selectedId = null;
api.setClass("c1");
return [first, [...s.edits]];
""",
    )
    assert found == [[[["a", "c2"]], True], [["a", "c2"]]]


@needs_node
def test_nudge_and_resize_by_change_nothing_because_a_mask_has_no_box_to_move():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", [0.1, 0.1, 0.2, 0.2])], { selectedId: "a" });
const api = edits(s);
api.nudge(1, 0);
api.resizeBy(1, 0);
return [s.items[0].bbox, log.rendered.length];
""",
    )
    assert found == [[0.1, 0.1, 0.2, 0.2], 0]


@needs_node
def test_undo_follows_the_shared_review_and_can_undo_and_forget_undo_track_the_images():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a")]);
const api = edits(s);
const before = api.canUndo("img1");
s.undoable.add("img1");
const during = api.canUndo("img1");
api.forgetUndo("img1");
await api.undo("img1");
return [before, during, api.canUndo("img1"), requests.length];
""",
    )
    assert found == [False, True, False, 0]


@needs_node
def test_redraw_draws_again_and_refresh_reads_the_image_again():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a")]);
const api = edits(s);
api.redraw();
await api.refresh("img1");
return [log.rendered.length, log.forgot, requests.map((r) => r.url), log.loads];
""",
    )
    assert found[0] == 1 and found[1] == ["img1"]
    assert found[2] == ["/api/projects/p1/types/masks/labels/img1"] and found[3] == [["img1", False]]
