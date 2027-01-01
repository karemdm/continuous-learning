# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json


@needs_node
def test_tab_leaves_the_image_after_the_last_box_and_before_the_first_one():
    # Tab went round the boxes for ever, so the controls after the image could not be reached
    expression = (
        "[[1, 1], [1, -1], [2, 1], [2, -1], [null, 1], [null, -1]]"
        ".map(([at, step]) => EDITOR_API.atEdge({boxes: [{id: 1}, {id: 2}], selectedId: at}, step))"
    )
    module = ("components", "boxes", "box-editor-api.js")
    assert node_json(module, "EDITOR_API", expression) == [False, True, True, False, False, False]


SEVERAL = (
    "const { createEditorState } = await import("
    + json.dumps(STATIC_DIR.joinpath("js", "components", "boxes", "box-editor-state.js").as_uri())
    + """);
const log = { commits: [], selects: [] };
const s = createEditorState({
  host: document.createElement("div"),
  onCommit: (next, kind) => log.commits.push([kind, next.map((box) => [box.id, box.class_id, box.bbox.map((v) => Math.round(v * 100))])]),
  onSelect: (id, ids) => log.selects.push([id, ids]),
  onHover: () => undefined,
  currentClass: () => null,
  classOf: () => undefined,
  digitOf: () => null,
});
mod.EDITOR_API.setImage(s, 100, 100);
const box = (id, bbox) => ({ id, class_id: "c1", bbox, source: "human" });
mod.EDITOR_API.setBoxes(s, [box("a", [0, 0, 0.1, 0.1]), box("b", [0.5, 0.5, 0.1, 0.1]), box("c", [0.8, 0.1, 0.1, 0.1])]);
const api = Object.fromEntries(Object.entries(mod.EDITOR_API).map(([name, fn]) => [name, (...args) => fn(s, ...args)]));
"""
)


@needs_node
def test_several_selected_boxes_move_change_class_and_go_together_each_time_as_one_change():
    shown = dom_run(
        ("components", "boxes", "box-editor-api.js"),
        SEVERAL
        + """
        api.select("a");
        api.toggle("c");
        const two = { ids: api.selectedIds(), alone: api.selected(), told: log.selects.at(-1), resized: api.resizeBy(5, 5) };
        api.nudge(-5, 0);  // a is at the left edge: neither box moves left
        api.nudge(5, 10);
        api.setClassOfSelected("c2");
        api.deleteSelected();
        return { two, commits: log.commits, after: api.selectedIds(), told: log.selects.at(-1) };
        """,
    )
    assert shown["two"] == {"ids": ["a", "c"], "alone": None, "told": [None, ["a", "c"]], "resized": False}
    moves = [kind for kind, _ in shown["commits"]]
    assert moves == ["move", "move", "class", "delete"]
    assert shown["commits"][0][1][0][2] == [0, 0, 10, 10]
    assert shown["commits"][1][1] == [
        ["a", "c1", [5, 10, 10, 10]],
        ["b", "c1", [50, 50, 10, 10]],
        ["c", "c1", [85, 20, 10, 10]],
    ]
    assert [cls for _, cls, _ in shown["commits"][2][1]] == ["c2", "c1", "c2"]
    assert shown["commits"][3][1] == [["b", "c1", [50, 50, 10, 10]]]
    assert shown["after"] == []
    assert shown["told"] == [None, []]


@needs_node
def test_select_all_takes_the_boxes_shown_and_a_range_runs_from_the_selected_box_in_list_order():
    shown = dom_run(
        ("components", "boxes", "box-editor-api.js"),
        SEVERAL
        + """
        api.setVisibility(new Set(["b"]), null);
        api.selectAll();
        const all = api.selectedIds();
        api.setVisibility(new Set(), null);
        api.select("c");
        api.extendTo("a");
        const range = api.selectedIds();
        api.toggle("a");
        const out = { ids: api.selectedIds(), selected: s.selectedId };
        api.setBoxes([box("b", [0.5, 0.5, 0.1, 0.1])]);
        return { all, range, out, kept: api.selectedIds(), alone: api.selected()?.id };
        """,
    )
    assert shown["all"] == ["a", "c"]
    assert shown["range"] == ["a", "b", "c"]
    assert shown["out"] == {"ids": ["b", "c"], "selected": "c"}
    assert shown["kept"] == ["b"]
    assert shown["alone"] == "b"


@needs_node
def test_a_box_takes_a_track_and_a_filled_box_loses_its_mark_when_confirmed_or_moved():
    shown = dom_run(
        ("components", "boxes", "box-editor-api.js"),
        SEVERAL
        + """
        const marks = () => api.boxes().map((item) => [item.id, item.track ?? null, item.interpolated ?? false]);
        api.setBoxes([{ ...box("a", [0, 0, 0.1, 0.1]), track: 1, interpolated: true }, { ...box("b", [0.5, 0.5, 0.1, 0.1]), track: 2, interpolated: true }]);
        const given = [api.setTrack("a", 4), api.setTrack("a", 4)];
        const withTrack = marks();
        const node = s.shapes.querySelector('[data-box="a"]');
        const drawn = [node.classList.contains("is-interpolated"), node.querySelector(".box-chip-track")?.textContent ?? null];
        const confirmedNow = [api.confirmFilled("a"), api.confirmFilled("a")];
        api.select("b");
        api.nudge(5, 0);
        api.duplicate("b");
        api.setTrack("b", null);
        return { given, withTrack, drawn, confirmedNow, after: marks(), kinds: log.commits.map(([kind]) => kind) };
        """,
    )
    assert shown["given"] == [True, False]  # the same track again changes nothing
    assert shown["withTrack"] == [["a", 4, True], ["b", 2, True]]  # a track alone keeps the mark
    assert shown["drawn"] == [True, "ui.boxes.track.mark"]  # dashed, with its track on the chip
    assert shown["confirmedNow"] == [True, False]
    assert shown["after"][:2] == [["a", 4, False], ["b", None, False]]  # moved: a keyframe from now on
    assert shown["after"][2][1:] == [None, False]  # a duplicate is another object
    assert shown["kinds"] == ["track", "confirm", "move", "add", "track"]
