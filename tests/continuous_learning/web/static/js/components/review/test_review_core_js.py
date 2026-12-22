from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "review-core.js")

STATE = """
const calls = [];
const items = [
  { id: "a", class_id: "c1", level: "likely", score: 0.9 },
  { id: "b", class_id: "c2", level: "uncertain", score: 0.4 },
  { id: "c", class_id: "c1", level: "likely", score: 0.8, pending: true },
];
const s = {
  items, edits: new Map(), hiddenIds: new Set(), selectedId: null, editing: false, found: {},
  isolatedClass: null, host: document.createElement("div"), surface: document.createElement("div"),
  classOf: (id) => ({ c1: { name: "Crack", color: "#f00" } })[id] ?? null,
  announce() {}, onChange() {}, undoable: new Set(), queue: new Map(),
  levels: new Set(["likely", "uncertain"]),
  shape: {
    render: () => calls.push("render"),
    describe: (_, item) => `item ${item.id}`,
    classIdOf: (_, item) => item.class_id,
    reachable: (state) => state.items.filter((item) => !item.pending && !state.hiddenIds.has(item.id)),
  },
};
"""


@needs_node
def test_a_review_derives_its_waiting_visible_and_reachable_suggestions_from_what_passes():
    shown = dom_run(
        MODULE,
        STATE
        + """
        const { waiting, visible, reachable } = mod.deriveReach((_, item) => item.score >= 0.5);
        s.hiddenIds.add("a");
        return [waiting(s).map((i) => i.id), visible(s, items[0]), visible(s, items[1]),
                reachable(s).map((i) => i.id)];
        """,
    )
    assert shown == [["a"], False, False, []]


@needs_node
def test_clear_drops_the_suggestions_and_the_selection_and_draws_again():
    shown = dom_run(
        MODULE,
        STATE
        + """
        s.selectedId = "a"; s.editing = true; s.edits.set("a", "c2");
        mod.clear(s);
        return [s.found, s.items, s.edits.size, s.editing, s.selectedId, calls];
        """,
    )
    assert shown == [None, [], 0, False, None, ["render"]]


@needs_node
def test_the_size_and_the_zoom_of_the_image_reach_the_review():
    shown = dom_run(
        MODULE,
        STATE
        + """
        mod.setImage(s, 640, 480);
        mod.setZoom(s, 2);
        return [s.size, s.host.style.getPropertyValue("--zoom")];
        """,
    )
    assert shown == [{"width": 640, "height": 480}, "2"]


@needs_node
def test_a_suggestion_is_described_with_its_class_and_its_sentence():
    shown = dom_run(
        MODULE,
        STATE
        + """
        return [mod.look(s, items[0]), mod.look(s, items[1]).name, mod.describeOne(s, "b"),
                mod.describeOne(s, "zz")];
        """,
    )
    assert shown == [
        {"name": "Crack", "color": "#f00", "level": "likely", "text": "item a", "classId": "c1"},
        "c2",
        "item b",
        "",
    ]


@needs_node
def test_the_walk_goes_round_and_tells_when_it_reaches_an_end():
    shown = dom_run(
        MODULE,
        STATE
        + """
        s.selectedId = "a";
        const edges = [mod.atEdge(s, 1), mod.atEdge(s, -1)];
        s.selectedId = "b";
        const last = [mod.atEdge(s, 1), mod.atEdge(s, -1)];
        s.shape.reachable = () => [];
        return [edges, last, mod.walk(s, 1)];
        """,
    )
    assert shown == [[False, True], [True, False], False]


@needs_node
def test_hiding_the_selected_suggestion_selects_the_next_one():
    shown = dom_run(
        MODULE,
        STATE
        + """
        s.selectedId = "a";
        mod.setHidden(s, ["a"], "c1");
        return [[...s.hiddenIds], s.isolatedClass, s.selectedId, calls];
        """,
    )
    assert shown == [["a"], "c1", "b", ["render"]]
