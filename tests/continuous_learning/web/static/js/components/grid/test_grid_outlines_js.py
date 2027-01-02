# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("components", "grid", "grid-outlines.js")

SETUP = """
const asked = [];
const OUTLINES = {
  i1: [{ class_id: "c1", kind: "box", bbox: [0.1, 0.2, 0.5, 0.25] }, { class_id: "c1", kind: "mask", bbox: [0, 0, 1, 1] },
    { class_id: "c9", points: [[0, 0], [1, 0], [1, 1]] },
    { class_id: "c1", kind: "mask", bbox: [0, 0, 0.5, 1], rings: [[[0, 0], [0.5, 0], [0.5, 1]]] }],
  i2: [],
  i4: [{ class_id: "c1", kind: "box", bbox: [0, 0, 0.5, 0.5], suggested: true },
    { class_id: "c1", kind: "region", bbox: [0, 0, 0.5, 1], rings: [[[0, 0], [0.5, 0], [0.5, 1]]], suggested: true, level: "dont_know" }],
};
globalThis.fetch = async (url) => {
  asked.push(decodeURIComponent(url));
  return { ok: true, status: 200, json: async () => ({ items: OUTLINES, guesses: { i4: 150 } }), headers: new Headers() };
};
const grid = document.createElement("ul");
document.body.append(grid);
const make = (type = "detection", classes = [{ id: "c1", color: "#ff0000" }]) =>
  mod.createOutlines({ projectId: "p1", type, classes, grid });
const tile = (image) => {
  const cell = document.createElement("li");
  cell.setAttribute("data-id", image.id);
  cell.append(document.createElement("img"));
  cell.firstChild.className = "thumb-img";
  grid.append(cell);
  return cell;
};
const IMAGE = { id: "i1", boxes: 3, width: 200, height: 100 };
"""


@needs_node
def test_outlines_are_read_in_batches_and_drawn_in_the_frame_of_the_picture():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const outlines = make();
        const one = tile(IMAGE);
        const two = tile({ id: "i2", boxes: 1, width: 200, height: 100 });
        const none = tile({ id: "i3", boxes: 0, width: 200, height: 100 });
        outlines.decorate(one, IMAGE);
        outlines.decorate(two, { id: "i2", boxes: 1, width: 200, height: 100 });
        outlines.decorate(none, { id: "i3", boxes: 0 });
        const guessed = { id: "i4", boxes: 0, width: 200, height: 100, suggestion: { class_id: "c1", level: "uncertain" } };
        const four = tile(guessed);
        four.append(Object.assign(document.createElement("span"), { className: "thumb-marks-guesses" }));
        outlines.decorate(four, guessed);
        await new Promise((done) => setTimeout(done, 20));
        const layer = one.querySelector(".thumb-outlines");
        const shapes = layer.children.map((n) => [n.localName, n.getAttribute("class"), n.getAttribute("stroke")]);
        return {
          asked, frame: [layer.getAttribute("viewBox"), layer.getAttribute("preserveAspectRatio")],
          shapes, rect: layer.children[0].getAttribute("x") + "," + layer.children[0].getAttribute("width"),
          empty: two.querySelector(".thumb-outlines"),
          path: layer.querySelector("path").getAttribute("d"),
          guess: four.querySelector(".thumb-outlines").children.map((n) => [n.localName, n.getAttribute("class")]),
          counted: four.querySelector(".thumb-marks-guesses").textContent,
        };
        """,
    )
    assert len(shown["asked"]) == 1 and shown["asked"][0].endswith("/types/detection/outlines?ids=i1,i2,i4")
    assert shown["frame"] == ["0 0 200 100", "xMidYMid meet"]
    assert shown["shapes"] == [
        ["rect", "outline", "#ff0000"],
        ["rect", "outline is-frame", "#ff0000"],  # a mask whose pixels are not known: its box, not tinted
        ["polygon", "outline", "currentColor"],
        ["path", "outline", "#ff0000"],  # a mask of a person: its traced pixels, no box
    ]
    assert shown["rect"] == "20,100"
    assert shown["path"] == "M0,0L100,0L100,100Z"
    assert shown["empty"] is None
    # a guess is never tinted as a box; a suggested region fills its pixels in a frame dashed by its level
    assert shown["guess"] == [
        ["rect", "outline is-suggested is-likely is-frame"],
        ["path", "outline is-suggested is-dont_know is-fill"],
        ["rect", "outline is-suggested is-dont_know is-frame"],
    ]
    assert shown["counted"] == "150"  # the corner mark counts every suggestion, not only the outlines drawn
    css = read_static("css", "label-side.css")
    for level in ("uncertain", "dont_know"):
        assert f".thumb-outlines .outline.is-{level} {{ stroke-dasharray:" in css


@needs_node
def test_forget_reads_the_outlines_again_though_the_counts_of_the_image_are_the_same():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const outlines = make();
        outlines.decorate(tile(IMAGE), IMAGE);
        await new Promise((done) => setTimeout(done, 20));
        outlines.decorate(tile(IMAGE), IMAGE);
        await new Promise((done) => setTimeout(done, 20));
        const cached = asked.length;
        outlines.forget();
        outlines.decorate(tile(IMAGE), IMAGE);
        await new Promise((done) => setTimeout(done, 20));
        return [cached, asked.length];
        """,
    )
    assert shown == [1, 2]


@needs_node
def test_the_switch_is_remembered_per_project_and_starts_on():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const first = make();
        const start = [grid.classList.contains("hide-outlines"), first.button.getAttribute("aria-pressed")];
        first.button.click();
        const off = [grid.classList.contains("hide-outlines"), localStorage.getItem("cl.outlines_p1")];
        const again = make();
        const kept = grid.classList.contains("hide-outlines");
        again.button.click();
        return { start, off, kept, on: [grid.classList.contains("hide-outlines"), localStorage.getItem("cl.outlines_p1")] };
        """,
    )
    assert shown["start"] == [False, "true"]
    assert shown["off"] == [True, "0"]
    assert shown["kept"] is True
    assert shown["on"] == [False, "1"]


@needs_node
def test_a_type_with_no_objects_has_no_switch_and_asks_for_nothing():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const outlines = make("classification");
        outlines.decorate(tile(IMAGE), IMAGE);
        await new Promise((done) => setTimeout(done, 20));
        return [outlines.button, asked.length];
        """,
    )
    assert shown == [None, 0]


def test_the_data_page_puts_the_switch_before_the_size_control():
    build = read_static("js", "components", "data", "data-build.js")
    assert 'q("#thumb-size").before(s.outlines.button);' in build
