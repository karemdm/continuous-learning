from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "boxes", "box-review-api.js")
BOXES = STATIC_DIR.joinpath("js", "components", "boxes").as_uri()

SETUP = """
globalThis.CSS = { escape: (v) => String(v) };
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const st = await import("BOXES_URL/box-review-state.js");
const ans = await import("BOXES_URL/box-review-answers.js");
const said = [], picked = [], hovered = [], saved = [], requests = [], forgot = [];
let rev = 1;
globalThis.fetch = async (url, init) => {
  requests.push({ url, body: init.body ? JSON.parse(init.body) : null });
  return { ok: true, status: 200, json: async () => ({ rev: ++rev }), headers: new Headers() };
};
const s = st.createReviewState({
  host: document.createElement("div"), projectId: "p", type: "detection",
  session: { flush: async () => {}, state: () => ({ rev: 1 }), load: async () => ({ rev: 1 }),
    adopt: (id, out) => out },
  classOf: (id) => ({ c1: { name: "Snow", color: "#fff" }, c2: { name: "Rock", color: "#000" } })[id],
  imageId: () => "img", onChange: () => {}, onSaved: (id, out) => saved.push(id),
  onChanged: () => {}, announce: (m) => said.push(m), onPick: (id) => picked.push(id),
  onHover: (id) => hovered.push(id),
});
s.shape = ans.BOX_SHAPE;
s.size = { width: 100, height: 100 };
s.reader = { load: async () => null, forget: (id) => forgot.push(id), clear: () => forgot.push("all") };
s.items = [
  { id: "a", bbox: [0, 0, 0.5, 0.5], class_id: "c1", score: 0.9, level: "likely" },
  { id: "b", bbox: [0.1, 0.1, 0.2, 0.2], class_id: "c2", score: 0.3, level: "uncertain" },
  { id: "c", bbox: [0.6, 0.6, 0.2, 0.2], class_id: "c1", score: 0.8, level: "likely", pending: true },
];
s.selectedId = "a";
const api = mod.REVIEW_API;
""".replace("BOXES_URL", BOXES)


@needs_node
def test_the_counts_and_the_list_cover_the_suggestions_that_wait_and_pass_the_slider():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const before = { tally: api.tally(s), count: api.count(s), acceptable: api.acceptable(s) };
        api.setThreshold(s, 0.5);
        return { before, after: api.tally(s), list: api.list(s), index: api.index(s),
                 selectedId: s.selectedId };
        """,
    )
    assert shown["before"] == {"tally": {"shown": 2, "total": 2}, "count": 2, "acceptable": 1}
    assert shown["after"] == {"shown": 1, "total": 2}
    assert shown["list"] == [
        {"id": "a", "class_id": "c1", "bbox": [0, 0, 0.5, 0.5], "level": "likely", "edited": False}
    ]
    assert (shown["index"], shown["selectedId"]) == (0, "a")


@needs_node
def test_a_level_toggle_that_hides_the_selected_suggestion_moves_the_selection_to_the_first_reachable_one():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        api.setLevels(s, new Set(["uncertain"]));
        const first = { selected: s.selectedId, drawn: s.surface.children.map((n) => n.dataset.sg) };
        api.setLevels(s, new Set());
        return { first, none: s.selectedId, active: api.active(s) };
        """,
    )
    assert shown == {"first": {"selected": "b", "drawn": ["b"]}, "none": None, "active": False}


@needs_node
def test_walk_goes_round_at_the_ends_and_at_edge_tells_when_tab_may_leave_the_image():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const out = { edgeAtFirst: [api.atEdge(s, 1), api.atEdge(s, -1)] };
        out.walked = [api.walk(s, 1), s.selectedId];
        out.edgeAtLast = [api.atEdge(s, 1), api.atEdge(s, -1)];
        out.round = [api.walk(s, 1), s.selectedId];
        out.back = [api.walk(s, -1), s.selectedId];
        s.items.forEach((i) => { i.pending = true; });
        out.empty = api.walk(s, 1);
        return out;
        """,
    )
    assert shown["edgeAtFirst"] == [False, True]
    assert shown["walked"] == [True, "b"]
    assert shown["edgeAtLast"] == [True, False]
    assert shown["round"] == [True, "a"]
    assert shown["back"] == [True, "b"]
    assert shown["empty"] is False


@needs_node
def test_a_click_picks_the_smallest_box_under_it_and_a_repeated_click_goes_to_the_next_one():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const point = { x: 0.15, y: 0.15 };
        const out = { has: api.hasAt(s, point), none: api.hasAt(s, { x: 0.9, y: 0.9 }) };
        api.pickAt(s, point);
        out.first = [s.selectedId, [...picked]];
        api.pickAt(s, point);
        out.second = [s.selectedId, [...picked]];
        api.pickAt(s, { x: 0.9, y: 0.9 });
        out.empty = [s.selectedId, picked.length];
        return out;
        """,
    )
    assert shown["has"] is True and shown["none"] is False
    assert shown["first"] == ["b", ["b"]]
    assert shown["second"] == ["a", ["b", "a"]]
    assert shown["empty"] == ["a", 2]


@needs_node
def test_the_correct_state_keeps_a_moved_or_reclassified_box_and_leaving_it_drops_the_change():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const out = { editing: api.editing(s) };
        api.setEditing(s, true);
        api.setClass(s, "c2");
        api.nudge(s, 10, 20);
        out.edit = [...s.edits.get("a").bbox].map((v) => Math.round(v * 100) / 100);
        out.cls = s.edits.get("a").class_id;
        out.look = api.look(s, s.items[0]);
        out.listed = api.list(s)[0].edited;
        api.resizeBy(s, 10, 10);
        out.wide = Math.round(s.edits.get("a").bbox[2] * 100) / 100;
        api.setEditing(s, false);
        out.after = [api.editing(s), s.edits.has("a")];
        s.selectedId = "c";
        api.setEditing(s, true);
        out.pendingRefused = api.editing(s);
        return out;
        """,
    )
    assert shown["editing"] is False
    assert shown["edit"] == [0.1, 0.2, 0.5, 0.5] and shown["cls"] == "c2"
    assert shown["look"]["name"] == "Rock" and shown["look"]["classId"] == "c2"
    assert shown["listed"] is True and shown["wide"] == 0.6
    assert shown["after"] == [False, False] and shown["pendingRefused"] is False


@needs_node
def test_hiding_the_selected_suggestion_selects_the_following_one_and_hover_marks_a_box():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        api.redraw(s);
        api.setHover(s, "b");
        const hovered1 = s.surface.children.filter((n) => n.classList.contains("is-hovered"))
          .map((n) => n.dataset.sg);
        api.setHidden(s, new Set(["a"]), "c2");
        return { hovered1, selected: s.selectedId, drawn: s.surface.children.map((n) => n.dataset.sg),
                 apart: s.surface.children.map((n) => n.classList.contains("is-apart")),
                 words: api.describeOne(s, "b"), unknown: api.describeOne(s, "zzz") };
        """,
    )
    assert shown["hovered1"] == ["b"]
    assert shown["selected"] == "b" and shown["drawn"] == ["b", "c"] and shown["apart"] == [False, True]
    assert shown["words"] == "ui.boxreview.describe" and shown["unknown"] == ""


@needs_node
def test_rejecting_a_suggestion_sends_one_review_request_and_removes_it_from_the_image():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const refused = api.rejectOne(s, "c");
        const accepted = api.rejectOne(s, "b");
        await s.chains.get("img");
        return { refused, accepted, requests, remaining: s.items.map((i) => i.id), selected: s.selectedId,
                 undo: api.canUndo(s, "img"), saved };
        """,
    )
    assert shown["refused"] is False and shown["accepted"] is True
    assert len(shown["requests"]) == 1
    assert shown["requests"][0]["url"].endswith("/suggestions/img/review")
    assert shown["requests"][0]["body"]["ops"] == [{"id": "b", "action": "reject"}]
    assert shown["remaining"] == ["a", "c"] and shown["selected"] == "a"
    assert shown["undo"] is True and shown["saved"] == ["img"]


@needs_node
def test_accepting_a_moved_box_sends_a_corrected_answer_and_forgetting_undo_drops_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        api.setEditing(s, true);
        api.nudge(s, 10, 0);
        const ok = api.accept(s);
        await s.chains.get("img");
        const op = requests[0].body.ops[0];
        const had = api.canUndo(s, "img");
        api.forgetUndo(s, "img");
        return { ok, op, had, now: api.canUndo(s, "img") };
        """,
    )
    assert shown["ok"] is True and shown["had"] is True and shown["now"] is False
    assert shown["op"]["id"] == "a" and shown["op"]["action"] == "accept"
    assert [round(v, 2) for v in shown["op"]["bbox"]] == [0.1, 0, 0.5, 0.5]


@needs_node
def test_the_small_setters_reach_the_host_the_reader_and_the_revealed_images():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        api.setZoom(s, 2.5);
        api.setPeek(s, true);
        const peek = s.host.classList.contains("is-peek");
        api.setPeek(s, false);
        api.setImage(s, 200, 100);
        api.forgetAll(s);
        await api.reveal(s, "img");
        return { zoom: s.host.style["--zoom"], peek, off: s.host.classList.contains("is-peek"),
                 size: s.size, forgot, revealed: [api.revealed(s, "img"), api.revealed(s, "other")] };
        """,
    )
    assert shown["zoom"] == "2.5" and shown["peek"] is True and shown["off"] is False
    assert shown["size"] == {"width": 200, "height": 100}
    assert shown["forgot"] == ["all"] and shown["revealed"] == [True, False]


@needs_node
def test_clear_empties_the_layer_and_the_selection_and_a_nothing_to_undo_press_sends_nothing():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await api.undo(s, "img");
        api.clear(s);
        return { requests: requests.length, items: s.items.length, selected: s.selectedId,
                 drawn: s.surface.children.length,
                 toasts: toasts.textContent };
        """,
    )
    assert shown["requests"] == 0 and shown["items"] == 0 and shown["selected"] is None
    assert shown["drawn"] == 0 and "ui.label.undo.nothing" in shown["toasts"]
