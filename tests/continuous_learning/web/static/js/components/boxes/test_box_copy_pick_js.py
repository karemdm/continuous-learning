# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-copy-pick.js")

SETUP = """
process.on("unhandledRejection", () => {});
const staged = [];
const BOXES = [
  { id: "a", class_id: "c1", bbox: [0, 0, 0.1, 0.1] },
  { id: "b", class_id: "c2", bbox: [0.2, 0.2, 0.1, 0.1] },
  { id: "c", class_id: "c1", bbox: [0.4, 0.4, 0.1, 0.1] },
];
const make = (extra = {}) => {
  const items = [{ id: "src", name: "first.jpg", boxes: 3 }, { id: "cur", name: "second.jpg", boxes: 0 }];
  return {
    shaped: false,
    signal: { aborted: false },
    byId: new Map([["c1", { id: "c1", name: "cat" }], ["c2", { id: "c2", name: "dog" }]]),
    say: (key) => key,
    q: () => document.createElement("div"),
    queue: { index: () => 1, itemAt: (i) => items[i] ?? null, current: () => items[1] },
    session: {
      load: async () => ({ boxes: BOXES }),
      state: () => ({ boxes: [], absent: [], complete: false }),
      stage: (id, state) => staged.push(state.boxes.map((box) => box.class_id)),
      seen: () => new Set(),
    },
    copies: new Map(),
    editor: { setBoxes() {}, select() {} },
    canvas: { element: { focus() {} } },
    ...extra,
  };
};
const dialog = () => document.body.querySelector("dialog");
const pause = () => new Promise((done) => setTimeout(done, 20));
const change = (node) => node.dispatchEvent(new Event("change", { bubbles: true }));
const ticks = (d) => d.querySelectorAll("input[type=checkbox]").map((box) => box.checked);
"""


@needs_node
def test_copy_some_lists_the_objects_and_one_class_filter_ticks_that_class_alone():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await mod.openCopyPick(make());
        const d = dialog();
        const select = d.querySelector("#copy-pick-class");
        const names = d.querySelectorAll(".copy-pick-list .check span").map((n) => n.textContent);
        const options = select.querySelectorAll("option").map((o) => o.textContent);
        select.value = "c2";
        change(select);
        const one = ticks(d);
        select.value = "";
        change(select);
        return { names, options, one, all: ticks(d) };
        """,
    )
    assert shown["names"] == ["1. cat", "2. dog", "3. cat"]
    assert shown["options"] == ["ui.boxes.copy.pick.all_classes (3)", "cat (2)", "dog (1)"]
    assert shown["one"] == [False, True, False]
    assert shown["all"] == [True, True, True]


@needs_node
def test_only_the_ticked_objects_are_copied_and_the_dialog_stays_open_until_something_is_ticked():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await mod.openCopyPick(make());
        const d = dialog();
        const go = () => d.querySelector(".dialog-foot .btn-primary").click();
        const boxes = d.querySelectorAll("input[type=checkbox]");
        boxes.forEach((box) => { box.checked = false; change(box); });
        go();
        await pause();
        const stayed = [d.open, staged.length, d.querySelector("[role=status]").textContent];
        boxes[1].checked = true;
        change(boxes[1]);
        go();
        await pause();
        return { stayed, staged, closed: dialog() === null };
        """,
    )
    assert shown["stayed"] == [True, 0, "ui.boxes.copy.pick.none"]
    assert shown["staged"] == [["c2"]]
    assert shown["closed"] is True


@needs_node
def test_the_button_is_offered_only_while_the_copy_itself_works():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        mod.buildCopyPick(s);
        mod.paintCopyPick(s);
        const offered = [s.copyPick.hidden, s.copyPick.title, s.copyPick.getAttribute("aria-label")];
        const empty = make({ session: { ...s.session, state: () => ({ boxes: [{ id: "x" }], absent: [] }) } });
        empty.copyPick = s.copyPick;
        mod.paintCopyPick(empty);
        return [offered, s.copyPick.hidden];
        """,
    )
    assert shown == [
        [False, "ui.boxes.copy.pick.arrow", "ui.boxes.copy.pick.arrow. ui.boxes.copy.pick.hint"],
        True,
    ]
