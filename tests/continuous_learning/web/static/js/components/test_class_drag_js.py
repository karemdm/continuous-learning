# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "class-drag.js")

SETUP = """
const list = document.createElement("ul");
const classes = ["a", "b", "c"].map((id) => ({ id, name: `class ${id}` }));
classes.forEach((item, i) => {
  const row = document.createElement("li");
  row.className = "class-row";
  row.dataset.class = item.id;
  row.rect = { left: 0, top: i * 40, right: 100, bottom: i * 40 + 40, width: 100, height: 40, x: 0, y: i * 40 };
  const grip = document.createElement("span");
  grip.className = "class-grip";
  row.append(grip);
  list.append(row);
});
const s = { list, classes, live: document.createElement("p"), dragged: null };
const saved = [];
const fire = (target, type, extra = {}) => {
  const event = new Event(type, { bubbles: true, cancelable: true });
  Object.assign(event, { dataTransfer: { setData() {} }, ...extra });
  target.dispatchEvent(event);
};
const rows = () => list.querySelectorAll(".class-row");
"""


@needs_node
def test_a_row_dragged_by_its_grip_and_dropped_last_saves_the_new_order_and_says_where_it_went():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.listenToDrag(s, async (order, keep) => { saved.push([order, keep]); s.classes = order.map((id) => classes.find((c) => c.id === id)); return true; });
        const first = rows()[0];
        fire(first.querySelector(".class-grip"), "pointerdown");
        const draggable = first.draggable;
        fire(first, "dragstart");
        const dragging = first.classList.contains("is-dragging");
        fire(rows()[1], "dragover", { clientY: 200 });
        fire(first, "dragend");
        await new Promise((resolve) => setTimeout(resolve, 0));
        return [draggable, dragging, saved, first.draggable, first.classList.contains("is-dragging"), s.live.textContent, s.dragged];
        """,
    )
    draggable, dragging, saved, after, still, said, dragged = shown
    assert draggable is True and dragging is True
    assert saved == [[["b", "c", "a"], {"focus": "a"}]]
    assert after is False and still is False and said == "ui.class.moved" and dragged is None


@needs_node
def test_a_drag_that_ends_where_it_started_saves_nothing():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.listenToDrag(s, async (order) => { saved.push(order); return true; });
        const first = rows()[0];
        fire(first.querySelector(".class-grip"), "pointerdown");
        fire(first, "dragstart");
        fire(first, "dragend");
        fire(rows()[1], "dragover", { clientY: 200 });  // no drag going on: nothing moves
        await new Promise((resolve) => setTimeout(resolve, 0));
        return [saved, rows().map((row) => row.dataset.class)];
        """,
    )
    assert shown == [[], ["a", "b", "c"]]
