# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "grid", "grid-keys.js")

SETUP = """
globalThis.getComputedStyle = () => ({ gridTemplateColumns: "100px 100px 100px 100px", rowGap: "0", overflowY: "auto" });
const asked = [];
globalThis.fetch = async (url) => {
  asked.push(String(url));
  const offset = Number(/offset=(\\d+)/.exec(url)[1]);
  const items = Array.from({ length: 20 }, (_, at) => ({ id: `i${offset + at}`, name: `n${offset + at}` }));
  return { ok: true, status: 200, json: async () => ({ items, total: 500 }), headers: new Headers() };
};
const scroller = document.createElement("div");
scroller.scrollBy = () => {};
const list = document.createElement("ul");
scroller.append(list);
document.body.append(scroller);
const opened = [];
const loaded = [0, 1, 2, 3, 4, 8, 9];
const make = () => {
  const images = new Array(500);
  loaded.forEach((at) => { images[at] = { id: `i${at}`, name: `n${at}` }; });
  return {
    list, scroller, images, total: 500, drawn: { from: 0, to: 0 }, pages: new Map([[0, "done"]]),
    selected: new Set(), anchor: 0, activeIndex: 0, changed: () => {}, onOpen: (index) => opened.push(index),
    clickOpens: false, signal: { aborted: false }, generation: 0, scope: { type: "detection" },
    classes: new Map(), filter: {}, projectId: "p1", newFrom: Infinity,
  };
};
const cellAtIndex = (index) => {
  const cell = document.createElement("li");
  cell.className = "thumb";
  cell.setAttribute("data-index", String(index));
  return cell;
};
"""


@needs_node
def test_the_end_key_reaches_the_last_position_of_the_whole_list_even_when_it_was_not_read():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        const cell = cellAtIndex(0);
        list.append(cell);
        const event = { key: "End", shiftKey: false, target: cell, preventDefault() {} };
        await mod.onGridKey(s, event);
        return { active: s.activeIndex, asked, read: Boolean(s.images[499]) };
        """,
    )
    assert shown["active"] == 499 and shown["read"] is True
    assert any("offset=480" in url for url in shown["asked"])


@needs_node
def test_a_range_skips_the_positions_whose_page_was_not_read():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        const cell = cellAtIndex(9);
        list.append(cell);
        await mod.onGridClick(s, { target: cell, detail: 1, shiftKey: true, ctrlKey: false, metaKey: false });
        return [...s.selected].sort();
        """,
    )
    assert shown == ["i0", "i1", "i2", "i3", "i4", "i8", "i9"]


@needs_node
def test_select_everything_takes_the_images_read_unless_a_list_of_ids_is_given():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        mod.selectEverything(s);
        const all = s.selected.size;
        mod.selectEverything(s, ["i3", "i100"]);
        return [all, [...s.selected]];
        """,
    )
    assert shown == [7, ["i3", "i100"]]


@needs_node
def test_ctrl_a_selects_the_images_shown_and_pressed_again_every_match():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        globalThis.fetch = async (url) => {
          const offset = Number(/offset=(\\d+)/.exec(url)[1]);
          const items = Array.from({ length: Math.min(500, 500 - offset) }, (_, at) => ({ id: `i${offset + at}` }));
          return { ok: true, status: 200, json: async () => ({ items, total: 500 }), headers: new Headers() };
        };
        const s = make();
        s.loaded = loaded.length;
        const cell = cellAtIndex(0);
        list.append(cell);
        const press = () => mod.onGridKey(s, { key: "a", ctrlKey: true, target: cell, preventDefault() {} });
        press();
        const first = s.selected.size;
        press();
        await new Promise((done) => setTimeout(done, 20));
        return [first, s.selected.size];
        """,
    )
    assert shown == [7, 500]
