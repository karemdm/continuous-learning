from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "review-state.js")

OPTIONS = """
const host = { name: "host" };
const classOf = (id) => ({ id });
const options = (extra = {}) => ({ host, projectId: "p1", type: "masks", session: { name: "session" },
  classOf, imageId: () => "img1", onChange() {}, onSaved() {}, onChanged() {}, announce() {}, ...extra });
"""


@needs_node
def test_the_state_keeps_what_the_screen_gave_it():
    found = dom_run(
        MODULE,
        OPTIONS
        + """
const s = mod.createState(options());
return [s.host === host, s.projectId, s.type, s.session.name, s.classOf === classOf, s.imageId()];
""",
    )
    assert found == [True, "p1", "masks", "session", True, "img1"]


@needs_node
def test_a_new_state_starts_with_nothing_selected_loaded_or_answered():
    found = dom_run(
        MODULE,
        OPTIONS
        + """
const s = mod.createState(options());
return {
  items: s.items, found: s.found, selected: s.selectedId, editing: s.editing, size: s.size,
  threshold: s.threshold, hover: s.hoverId, isolated: s.isolatedClass,
  sets: [s.revealed.size, s.edits.size, s.undoable.size, s.chains.size, s.hiddenIds.size],
};
""",
    )
    assert found == {
        "items": [],
        "found": None,
        "selected": None,
        "editing": False,
        "size": {"width": 1, "height": 1},
        "threshold": 0,
        "hover": None,
        "isolated": None,
        "sets": [0, 0, 0, 0, 0],
    }


@needs_node
def test_every_level_is_shown_unless_the_screen_names_some():
    found = dom_run(
        MODULE,
        OPTIONS
        + """
const all = mod.createState(options());
const some = mod.createState(options({ levels: ["likely"] }));
return [[...all.levels], [...some.levels]];
""",
    )
    assert found == [["likely", "uncertain"], ["likely"]]


@needs_node
def test_the_pick_and_hover_callbacks_default_to_ones_that_do_nothing():
    found = dom_run(
        MODULE,
        OPTIONS
        + """
const s = mod.createState(options());
const calls = [];
const given = mod.createState(options({ onPick: (id) => calls.push(id), onHover: (id) => calls.push(id) }));
given.onPick("a");
given.onHover("b");
return [s.onPick("a"), s.onHover("b"), calls];
""",
    )
    assert found == [None, None, ["a", "b"]]


@needs_node
def test_two_states_do_not_share_their_collections():
    found = dom_run(
        MODULE,
        OPTIONS
        + """
const first = mod.createState(options());
const second = mod.createState(options());
first.edits.set("a", "c1");
first.items.push({ id: "a" });
first.levels.delete("likely");
return [second.edits.size, second.items.length, [...second.levels]];
""",
    )
    assert found == [0, 0, ["likely", "uncertain"]]
