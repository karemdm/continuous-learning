from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "mask-fix.js")

SETUP = """
const log = { edits: [], tools: 0 };
const item = { set: new Uint8Array(100), setSize: { width: 10, height: 10 } };
const pad = mod.createMaskFix({
  target: () => item,
  image: () => ({ width: 100, height: 100 }),
  onEdit: (changed, final) => log.edits.push([changed === item, final]),
  onTool: () => { log.tools += 1; },
});
pad.element.rect = { left: 0, top: 0, right: 100, bottom: 100, width: 100, height: 100 };
const ev = (type, x, y, extra = {}) => Object.assign(
  new Event(type, { bubbles: true, cancelable: true }),
  { button: 0, clientX: x, clientY: y, pointerId: 1, pointerType: "mouse", isPrimary: true }, extra);
const fire = (type, x, y, extra) => pad.element.dispatchEvent(ev(type, x, y, extra));
const count = () => item.set.reduce((sum, value) => sum + value, 0);
"""


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_a_drag_paints_pixels_of_the_working_grid_and_ends_as_one_step_to_take_back():
    found = run("""
    fire("pointerdown", 20, 20);
    const first = count();
    fire("pointermove", 70, 20);
    fire("pointerup", 70, 20);
    return [first > 0, count() > first, item.set[2 * 10 + 2], item.set[2 * 10 + 7], item.history.length,
      pad.touched(item), log.edits.at(-1), item.original.every((value) => value === 0)];
    """)
    assert found == [True, True, 1, 1, 1, True, [True, True], True]


@needs_node
def test_the_right_button_and_the_eraser_take_pixels_away_and_the_brush_adds_them():
    found = run("""
    item.set.fill(1);
    fire("pointerdown", 50, 50, { button: 2 });
    fire("pointerup", 50, 50, { button: 2 });
    const right = [item.set[5 * 10 + 5], item.set[0]];
    pad.setTool("eraser");
    fire("pointerdown", 10, 10);
    fire("pointerup", 10, 10);
    return [right, item.set[1 * 10 + 1], pad.tool(), count() < 100];
    """)
    assert found == [[0, 1], 0, "eraser", True]


@needs_node
def test_a_stroke_that_changes_nothing_is_not_a_step_and_the_pad_ignores_other_buttons():
    found = run("""
    pad.setTool("eraser");
    fire("pointerdown", 50, 50);
    fire("pointerup", 50, 50);
    const empty = [item.history.length, pad.touched(item), log.edits.at(-1)];
    fire("pointerdown", 50, 50, { button: 1 });
    fire("pointerdown", 50, 50, { pointerType: "touch", isPrimary: false });
    fire("pointerup", 50, 50);
    return [empty, log.edits.length];
    """)
    assert found == [[0, False, [True, True]], 1]


@needs_node
def test_undo_takes_strokes_back_one_by_one_and_restore_gives_the_model_pixels_again():
    found = run("""
    fire("pointerdown", 20, 20);
    fire("pointerup", 20, 20);
    const one = count();
    fire("pointerdown", 80, 80);
    fire("pointerup", 80, 80);
    const two = count();
    const undone = [pad.undo(item), count() === one];
    const restored = [pad.restore(item), count(), item.history.length, pad.touched(item)];
    const spent = [pad.undo(item), pad.restore({ set: new Uint8Array(1) })];
    return [two > one, undone, restored, spent];
    """)
    assert found == [True, [True, True], [True, 0, 0, False], [False, False]]


@needs_node
def test_the_ring_follows_the_pointer_at_the_size_of_the_brush_and_hides_on_leaving():
    found = run("""
    const ring = pad.element.querySelector(".brush-ring");
    fire("pointermove", 50, 25);
    const placed = [ring.hidden, ring.style.left, ring.style.top, ring.style.width, ring.style.height];
    pad.setTool("eraser");
    fire("pointermove", 50, 25);
    const eraser = ring.classList.contains("is-eraser");
    fire("pointerleave", 50, 25);
    const left = ring.hidden;
    pad.hideRing();
    return [placed, eraser, left, ring.hidden];
    """)
    assert found == [[False, "50%", "25%", "24%", "24%"], True, True, True]


@needs_node
def test_the_tool_and_the_size_change_within_limits_and_tell_the_strip():
    found = run("""
    pad.setTool("pen");
    pad.setTool("brush");
    const same = log.tools;
    pad.setTool("eraser");
    const start = pad.size();
    pad.resize(true, false);
    const grown = pad.size();
    pad.resize(false, true);
    const shrunk = pad.size();
    pad.setSize(5000);
    const high = pad.size();
    pad.setSize(-3);
    return [same, log.tools, start, grown > start, shrunk < grown, high, pad.size()];
    """)
    assert found == [0, 3, 24, True, True, 300, 1]


@needs_node
def test_reduced_tells_whether_the_grid_is_smaller_than_the_image():
    found = run("""
    return [pad.reduced(item), pad.reduced({ setSize: { width: 100, height: 100 } }), pad.reduced({}),
      pad.reduced(null)];
    """)
    assert found == [True, False, False, False]
