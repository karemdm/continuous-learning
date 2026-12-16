from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-editor-state.js")


@needs_node
def test_a_new_editor_holds_its_layers_inside_one_surface_in_the_select_tool():
    shown = dom_run(
        MODULE,
        """
        const s = mod.createEditorState({ host: null, onCommit: () => 1 });
        return {
          classes: s.surface.children.map((c) => c.className),
          tool: [s.tool, s.surface.dataset.tool],
          hidden: [s.draft.hidden, s.readout.hidden, s.marker.hidden, s.shapes.hidden],
          empty: [s.boxes.length, s.selectedId, s.hiddenIds.size, s.isolatedClass],
          callback: typeof s.onCommit,
        };
        """,
    )
    assert shown["classes"] == ["box-shapes", "box-draft", "box-corner", "box-readout"]
    assert shown["tool"] == ["select", "select"]
    assert shown["hidden"] == [True, True, True, False]
    assert shown["empty"] == [0, None, 0, None]
    assert shown["callback"] == "function"


@needs_node
def test_the_smallest_box_is_six_pixels_of_the_image_and_never_more_than_the_image():
    shown = dom_run(
        MODULE,
        """
        return [
          [mod.minW({ size: { width: 600, height: 300 } }), mod.minH({ size: { width: 600, height: 300 } })],
          [mod.minW({ size: { width: 3, height: 3 } }), mod.minH({ size: { width: 3, height: 3 } })],
        ];
        """,
    )
    assert shown == [[0.01, 0.02], [1, 1]]


@needs_node
def test_a_box_is_placed_in_percent_of_the_image():
    shown = dom_run(
        MODULE,
        """
        const node = document.createElement("div");
        mod.place(node, [0.1, 0.25, 0.5, 0.125]);
        return [node.style.left, node.style.top, node.style.width, node.style.height];
        """,
    )
    assert shown == ["10%", "25%", "50%", "12.5%"]


@needs_node
def test_the_box_spanned_by_two_points_is_kept_inside_the_image_whatever_the_drag_direction():
    shown = dom_run(
        MODULE,
        """
        return [
          mod.spanned({ x: 0.5, y: 0.5 }, { x: 0.25, y: 0.75 }),
          mod.spanned({ x: -0.5, y: 0.2 }, { x: 1.5, y: 0.2 }),
        ];
        """,
    )
    assert shown == [[0.25, 0.5, 0.25, 0.25], [0, 0.2, 1, 0]]
