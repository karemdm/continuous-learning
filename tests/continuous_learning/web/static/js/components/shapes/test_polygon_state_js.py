from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "polygon-state.js")


@needs_node
def test_a_new_state_starts_empty_on_the_select_tool_in_add_mode():
    script = """
    const s = mod.createState({ host: "H" });
    return {
      host: s.host, shapes: s.shapes, tool: s.tool, mode: s.mode, size: s.size, selected: s.selectedId,
      hover: s.hoverId, draft: s.draft, gesture: s.gesture, isolated: s.isolatedClass, snap: s.snapEdges,
      picked: [...s.picked], hidden: [...s.hiddenIds], taken: [...s.taken], fill: s.fillShare,
      message: s.message,
    };
    """
    assert dom_run(MODULE, script) == {
        "host": "H",
        "shapes": [],
        "tool": "select",
        "mode": "add",
        "size": {"width": 1, "height": 1},
        "selected": None,
        "hover": None,
        "draft": None,
        "gesture": None,
        "isolated": None,
        "snap": False,
        "picked": [],
        "hidden": [],
        "taken": [],
        "fill": 0.2,
        "message": None,
    }


@needs_node
def test_the_callbacks_the_screen_gave_are_the_ones_the_state_holds():
    script = """
    const options = {};
    for (const name of ["onCommit", "onSelect", "onHover", "currentClass", "classOf", "digitOf", "maskUrl"]) {
      options[name] = () => name;
    }
    const s = mod.createState(options);
    return Object.keys(options).map((name) => s[name] === options[name]);
    """
    assert dom_run(MODULE, script) == [True] * 7


@needs_node
def test_the_optional_callbacks_default_to_ones_that_do_nothing_and_a_missing_region_is_false():
    script = """
    const s = mod.createState({ host: null });
    const said = s.announce("x");
    const used = s.useRegion();
    const ready = s.onNextReady(true);
    const read = s.onMaskRead();
    return [said ?? null, used ?? null, ready ?? null, read ?? null, s.hasRegion(), s.segment];
    """
    assert dom_run(MODULE, script) == [None, None, None, None, False, None]


@needs_node
def test_optional_callbacks_given_by_the_screen_replace_the_defaults():
    script = """
    const seen = [];
    const s = mod.createState({
      announce: (text) => seen.push(text), hasRegion: () => true, segment: { ok: 1 },
      useRegion: () => seen.push("use"),
    });
    s.announce("hello");
    s.useRegion();
    return [seen, s.hasRegion(), s.segment];
    """
    assert dom_run(MODULE, script) == [["hello", "use"], True, {"ok": 1}]


@needs_node
def test_every_editor_gets_its_own_number_and_its_own_collections():
    script = """
    const a = mod.createState({});
    const b = mod.createState({});
    a.picked.add("0:1");
    a.taken.add("x");
    a.shapes.push(1);
    return [b.uid - a.uid, a.uid > 0, b.picked.size, b.taken.size, b.shapes.length, a.fingers !== b.fingers];
    """
    assert dom_run(MODULE, script) == [1, True, 0, 0, 0, True]
