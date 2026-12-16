from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-hooks.js")

SCREEN = """
const calls = [];
const log = (name) => (...args) => { calls.push([name, ...args]); };
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const s = {
  scopeMemory: "label_scope_p3",
  firstTool: "box",
  say: (key) => key,
  classes: [{ id: "a" }, { id: "b" }, { id: "c" }],
  classIds: [],
  filter: { kind: "to_label", classIds: [] },
  editor: {
    selected: () => null,
    select: log("editor.select"),
    setHover: log("editor.setHover"),
    setVisibility: log("editor.setVisibility"),
    setPeek: log("editor.setPeek"),
    deleteBox: log("editor.deleteBox"),
    duplicate: log("editor.duplicate"),
    tool: () => "select",
    setTool: log("editor.setTool"),
    brush: { active: () => false },
  },
  review: {
    setHover: log("review.setHover"),
    setHidden: log("review.setHidden"),
    setPeek: log("review.setPeek"),
    rejectOne: (id) => { calls.push(["review.rejectOne", id]); return false; },
  },
  queue: { reload: log("queue.reload"), move: log("queue.move") },
  reviewFilter: { set: log("reviewFilter.set"), setNewer: log("reviewFilter.setNewer") },
  filters: { set: log("filters.set") },
  draw: { isOpen: () => false, hint: () => true, setTool: log("draw.setTool") },
  rail: { element: document.createElement("div"), setPressed: log("rail.setPressed"),
    setMarked: log("rail.setMarked") },
  canvas: { element: document.createElement("div"), setTune: log("canvas.setTune") },
  errorLayer: { setPeek: log("errorLayer.setPeek") },
  project: { type: "detection" },
  loadedModel: 2,
  session: { pending: () => false },
};
globalThis.fetch = async () => { throw new Error("offline"); };
"""


@needs_node
def test_the_shortcut_digit_of_a_class_is_its_place_and_none_after_the_ninth():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.classes = Array.from({ length: 11 }, (_, i) => ({ id: `k${i}` }));
        return [mod.digitOf(s, "k0"), mod.digitOf(s, "k8"), mod.digitOf(s, "k9"), mod.digitOf(s, "none")];
        """,
    )
    assert shown == [1, 9, None, None]


@needs_node
def test_a_swipe_moves_the_queue_except_while_draw_mode_is_open():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.swipeImage(s, 1);
        s.draw.isOpen = () => true;
        mod.swipeImage(s, -1);
        return calls;
        """,
    )
    assert shown == [["queue.move", 1]]


@needs_node
def test_a_new_filter_reloads_the_queue_and_clears_the_review_filter_outside_the_segments():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.filterChanged(s, { kind: "class", classIds: ["a", "b"] });
        const first = { filter: s.filter, classIds: s.classIds, calls: calls.slice() };
        calls.length = 0;
        mod.filterChanged(s, { kind: "review", classIds: undefined });
        await tick();
        return { first, calls, classIds: s.classIds };
        """,
    )
    assert shown["first"]["classIds"] == ["a", "b"]
    assert shown["first"]["calls"] == [
        ["reviewFilter.set", {"segment": None, "level": None}],
        ["queue.reload", {"kind": "class", "classIds": ["a", "b"]}],
    ]
    assert shown["calls"] == [["queue.reload", {"kind": "review"}]]
    assert shown["classIds"] == []


@needs_node
def test_show_everything_resets_the_review_filter_and_keeps_the_chosen_classes():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.classIds = ["b"];
        mod.showEverything(s);
        return { filter: s.filter, calls };
        """,
    )
    expected = {"kind": "class", "classIds": ["b"]}
    assert shown["filter"] == expected
    assert shown["calls"] == [
        ["reviewFilter.set", {"segment": None, "level": None}],
        ["filters.set", expected],
        ["queue.reload", expected],
    ]


@needs_node
def test_rows_hover_delete_and_visibility_go_to_the_box_or_the_suggestion_side():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.hoverRow(s, "x", false);
        mod.hoverRow(s, "y", true);
        mod.deleteRow(s, "x", false);
        mod.deleteRow(s, "y", true);
        mod.rowsVisibility(s, new Set(["x"]), "a", new Set(["y"]));
        mod.hideAll(s, true);
        return calls.map((c) => c.map((v) => (v instanceof Set ? [...v] : v)));
        """,
    )
    assert shown == [
        ["editor.setHover", "x"],
        ["review.setHover", None],
        ["editor.setHover", None],
        ["review.setHover", "y"],
        ["editor.deleteBox", "x"],
        ["review.rejectOne", "y"],
        ["editor.setVisibility", ["x"], "a"],
        ["review.setHidden", ["y"], "a"],
        ["editor.setPeek", True],
        ["review.setPeek", True],
        ["errorLayer.setPeek", True],
    ]


@needs_node
def test_a_newer_version_is_offered_and_the_tune_marks_its_tool():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.modelSeen(s, 2);
        mod.modelSeen(s, null);
        mod.modelSeen(s, 3);
        mod.tuneChanged(s, { brightness: 1.2 });
        mod.tuneChanged(s, null);
        return calls;
        """,
    )
    assert shown == [
        ["reviewFilter.setNewer", 3],
        ["canvas.setTune", {"brightness": 1.2}],
        ["rail.setMarked", "tune", True],
        ["canvas.setTune", None],
        ["rail.setMarked", "tune", False],
    ]


@needs_node
def test_draw_mode_takes_the_first_tool_with_one_hint_and_gives_back_the_tool_it_took():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.openDraw(s);
        const hint = toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim());
        const kept = s.toolBeforeDraw;
        calls.length = 0;
        mod.closeDraw(s);
        return { hint, kept, calls: calls.filter((c) => c[0] !== "rail.setPressed") };
        """,
    )
    assert shown["hint"] == ["ui.draw.two_taps"]
    assert shown["kept"] == "select"
    assert shown["calls"] == [
        ["editor.setTool", "select"],
        ["draw.setTool", "select"],
        ["editor.setPeek", False],
    ]


@needs_node
def test_a_new_scope_is_remembered_and_opened_through_the_address():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        globalThis.location = { hash: "" };
        localStorage.setItem("cl.project", "p3");
        mod.scopeChanged(s, { task: 4, job: 9 });
        const job = { hash: location.hash, memory: localStorage.getItem("cl.label_scope_p3") };
        mod.scopeChanged(s, { task: null, job: null });
        return { job, whole: location.hash, memory: localStorage.getItem("cl.label_scope_p3") };
        """,
    )
    assert shown["job"]["memory"] == "4/9"
    assert shown["job"]["hash"] == "#/p/p3/label/4/9"
    assert shown["whole"] == "#/p/p3/label"
    assert shown["memory"] != "4/9"
