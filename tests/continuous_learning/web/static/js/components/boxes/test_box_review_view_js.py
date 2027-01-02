from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "boxes", "box-review-view.js")
BOXES = STATIC_DIR.joinpath("js", "components", "boxes").as_uri()

SETUP = """
globalThis.CSS = { escape: (v) => String(v) };
const st = await import("BOXES_URL/box-review-state.js");
const ans = await import("BOXES_URL/box-review-answers.js");
let changes = 0;
const s = st.createReviewState({
  host: document.createElement("div"), projectId: "p", type: "detection", session: null,
  classOf: (id) => ({ c1: { name: "Snow", color: "#fff" } })[id], imageId: () => "img",
  onChange: () => { changes += 1; }, onSaved: () => {}, onChanged: () => {}, announce: () => {},
  onPick: () => {}, onHover: () => {},
});
s.shape = ans.BOX_SHAPE;
s.size = { width: 200, height: 100 };
s.items = [
  { id: "big", bbox: [0, 0, 0.5, 0.5], class_id: "c1", score: 0.9, level: "likely" },
  { id: "small", bbox: [0.1, 0.1, 0.2, 0.2], class_id: "c9", score: 0.4, level: "uncertain" },
  { id: "low", bbox: [0.6, 0.6, 0.1, 0.1], class_id: "c1", score: 0.1, level: "likely" },
];
s.threshold = 0.2;
const ids = () => s.surface.children.map((n) => n.dataset.sg);
""".replace("BOXES_URL", BOXES)


@needs_node
def test_describe_gives_the_key_of_the_sentence_and_render_draws_the_shown_boxes_largest_first():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const said = mod.describe(s, s.items[0]);
        mod.render(s);
        return { said, drawn: ids(), changes, dense: s.surface.classList.contains("is-dense"),
                 label: s.surface.children[0].getAttribute("aria-label"),
                 title: s.surface.children[1].getAttribute("title") };
        """,
    )
    assert shown["said"] == "ui.boxreview.describe"
    assert shown["drawn"] == ["big", "small"] and shown["changes"] == 1 and shown["dense"] is False
    assert shown["label"] == "ui.boxreview.describe" and shown["title"] == "ui.boxreview.describe"


@needs_node
def test_a_box_found_from_a_text_says_its_text():
    said = dom_run(
        MODULE,
        SETUP
        + """
        s.items[1].text = "a crack";
        return [mod.describe(s, s.items[0]), mod.describe(s, s.items[1])];
        """,
    )
    assert said == ["ui.boxreview.describe", "ui.boxreview.describe ui.boxreview.describe_text"]


@needs_node
def test_a_drawn_box_is_placed_in_percent_and_carries_its_level_and_state_classes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        s.edits.set("small", { class_id: "c9", bbox: [0.25, 0.5, 0.2, 0.1] });
        s.selectedId = "big";
        s.hoverId = "small";
        mod.render(s);
        const byId = (id) => s.surface.children.find((n) => n.dataset.sg === id);
        const small = byId("small");
        return { big: byId("big").className, small: small.className, left: small.style.left,
                 top: small.style.top,
                 width: small.style.width, height: small.style.height, role: small.getAttribute("role") };
        """,
    )
    assert shown["big"].split() == ["sg-box", "is-likely", "is-selected"]
    assert shown["small"].split() == ["sg-box", "is-uncertain", "is-edited", "is-hovered"]
    assert (shown["left"], shown["top"], shown["width"], shown["height"]) == ("25%", "50%", "20%", "10%")
    assert shown["role"] == "img"


@needs_node
def test_only_the_selected_box_that_is_not_waiting_for_an_answer_gets_the_eight_handles():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        s.selectedId = "big";
        mod.render(s);
        const handles = (id) => s.surface.children.find((n) => n.dataset.sg === id)
          .querySelectorAll("[data-handle]").map((h) => h.dataset.handle);
        const selected = handles("big");
        const other = handles("small");
        s.items[0].pending = true;
        mod.render(s);
        return { selected, other, pending: handles("big") };
        """,
    )
    assert shown["selected"] == ["nw", "n", "ne", "e", "se", "s", "sw", "w"]
    assert shown["other"] == [] and shown["pending"] == []


@needs_node
def test_hover_is_painted_and_restyle_moves_one_box_without_drawing_the_rest():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.render(s);
        const before = s.surface.children.slice();
        s.hoverId = "big";
        mod.paintHover(s);
        const first = s.surface.children.map((n) => n.classList.contains("is-hovered"));
        s.hoverId = null;
        mod.paintHover(s);
        s.edits.set("small", { class_id: "c9", bbox: [0.5, 0.25, 0.3, 0.3] });
        mod.restyle(s, s.items[1]);
        mod.restyle(s, { id: "missing", bbox: [0, 0, 1, 1] });
        const small = s.surface.children.find((n) => n.dataset.sg === "small");
        return { first, none: s.surface.children.map((n) => n.classList.contains("is-hovered")),
                 same: s.surface.children.every((n, i) => n === before[i]), left: small.style.left,
                 changes };
        """,
    )
    assert shown["first"] == [True, False] and shown["none"] == [False, False]
    assert shown["same"] is True and shown["left"] == "50%" and shown["changes"] == 1


@needs_node
def test_many_boxes_mark_the_layer_as_dense():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        s.threshold = 0;
        s.items = Array.from({ length: 300 }, (_, i) => ({ id: `i${i}`, bbox: [0, 0, 0.1, 0.1],
                                                          class_id: "c1",
                                                          score: 0.5, level: "likely" }));
        mod.render(s);
        const dense = s.surface.classList.contains("is-dense");
        s.items = s.items.slice(0, 2);
        mod.render(s);
        return { dense, after: s.surface.classList.contains("is-dense") };
        """,
    )
    assert shown == {"dense": True, "after": False}
