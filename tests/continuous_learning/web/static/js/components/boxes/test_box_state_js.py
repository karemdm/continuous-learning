from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-state.js")


@needs_node
def test_an_image_is_labeled_only_once_complete_and_started_with_a_box_or_an_absent_class():
    shown = dom_run(
        MODULE,
        """
        const base = { boxes: [], complete: false, absent: [] };
        const cases = [base, { ...base, boxes: [{ id: "a" }] }, { ...base, complete: true },
          { ...base, absent: ["c1"] }];
        return [cases.map((state) => mod.isLabeled(state)), cases.map((state) => mod.isStarted(state))];
        """,
    )
    assert shown == [[False, False, True, False], [False, True, True, True]]


@needs_node
def test_the_start_segment_keeps_the_saved_tab_while_it_has_images():
    shown = dom_run(
        MODULE,
        """
        const counts = { to_label: 3, to_review: 2, labeled: 1 };
        return [
          mod.startSegment("review", counts),
          mod.startSegment("labeled", counts),
          mod.startSegment(null, counts),
          mod.startSegment("bogus", counts),
        ];
        """,
    )
    assert shown == ["review", "labeled", "to_label", "to_label"]


@needs_node
def test_the_start_segment_moves_to_the_first_tab_that_has_images():
    shown = dom_run(
        MODULE,
        """
        return [
          mod.startSegment("review", { to_label: 4, to_review: 0, labeled: 2 }),
          mod.startSegment(null, { to_label: 0, to_review: 5, labeled: 2 }),
          mod.startSegment("to_label", { to_label: 0, to_review: 0, labeled: 2 }),
          mod.startSegment("labeled", null),
          mod.startSegment("nonsense", null),
        ];
        """,
    )
    assert shown == ["to_label", "review", "labeled", "labeled", "to_label"]


@needs_node
def test_a_new_state_of_boxes_starts_on_the_box_tool_with_keys_of_the_project_and_type():
    shown = dom_run(
        MODULE,
        """
        const project = { id: "p7", type: "detection", classes: [{ id: "c1", name: "Car" }, { id: "c2",
          name: "Bus" }] };
        const root = document.createElement("div");
        const inner = document.createElement("span");
        inner.id = "x";
        root.append(inner);
        const s = mod.createState({ root, project, signal: null, scope: null, restart: () => {} });
        return { shaped: s.shaped, firstTool: s.firstTool, toolBeforeDraw: s.toolBeforeDraw,
                 base: s.base, orderKey: s.orderKey, segmentKey: s.segmentKey, fillKey: s.fillKey,
                 scopeMemory: s.scopeMemory, byId: s.byId.get("c2").name, found: s.q("#x") === inner,
                 say: s.say("ui.some.key"), currentId: s.currentId, order: s.order, auto: s.autoAdvance };
        """,
    )
    assert shown == {
        "shaped": False,
        "firstTool": "box",
        "toolBeforeDraw": "box",
        "base": "/api/projects/p7/types/detection",
        "orderKey": "label_order.p7.detection",
        "segmentKey": "label_segment.p7.detection",
        "fillKey": "box_fill_p7",
        "scopeMemory": "label_scope_p7",
        "byId": "Bus",
        "found": True,
        "say": "ui.some.key",
        "currentId": None,
        "order": "default",
        "auto": True,
    }


@needs_node
def test_a_state_of_polygons_starts_on_the_polygon_tool_with_its_own_fill_key():
    shown = dom_run(
        MODULE,
        """
        const project = { id: "p1", type: "segmentation", classes: [] };
        const s = mod.createState({ root: document.createElement("div"), project, signal: null,
                                    scope: { task: 1, job: null }, restart: null });
        return { shaped: s.shaped, firstTool: s.firstTool, fillKey: s.fillKey, scope: s.scope,
                 copies: s.copies instanceof Map, tasks: s.tasks };
        """,
    )
    assert shown == {
        "shaped": True,
        "firstTool": "polygon",
        "fillKey": "shape_fill_p1",
        "scope": {"task": 1, "job": None},
        "copies": True,
        "tasks": [],
    }
