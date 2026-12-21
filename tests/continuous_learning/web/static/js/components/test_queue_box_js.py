# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "queue-box.js")

QUEUE = """
const classes = new Map([["c1", { id: "c1", name: "Crack", color: "#c00" }]]);
const s = { list: document.createElement("ul"), classes, start: 0, total: 2, filter: { kind: "all", classIds: [] }, current: 0, items: [
  { id: "i1", name: "a.jpg", reason: "unsure" },
  { id: "i2", name: "b.jpg", label: { class_id: "c1", source: "person" } },
] };
s.items.forEach((image, index) => s.list.append(mod.buildBox(s, image, index)));
const boxOf = (index) => s.list.children[index];
const read = (index) => ({
  label: boxOf(index).getAttribute("aria-label"),
  number: boxOf(index).querySelector(".queue-number").textContent,
  index: boxOf(index).dataset.index,
  labeled: boxOf(index).classList.contains("is-labeled"),
  reason: boxOf(index).querySelector(".queue-reason")?.getAttribute("title") ?? null,
  boxes: boxOf(index).querySelector(".queue-boxes")?.textContent ?? null,
});
"""


@needs_node
def test_a_box_names_the_reason_of_the_most_useful_order_in_its_title_and_its_spoken_label():
    first, second = dom_run(MODULE, QUEUE + "return [read(0), read(1)];")
    assert first["reason"] == "ui.review.reason.unsure"
    assert first["label"].endswith(", ui.review.reason.unsure") and not first["labeled"]
    assert second["reason"] is None and second["labeled"]
    assert (first["number"], second["number"]) == ("1", "2")


@needs_node
def test_a_box_put_back_renumbers_the_next_ones_and_an_image_is_found_by_its_id():
    shown = dom_run(
        MODULE,
        QUEUE
        + """
        s.items.splice(0, 0, { id: "i0", name: "z.jpg" });
        s.list.prepend(mod.buildBox(s, s.items[0], 0));
        s.total = 3;
        boxOf(0).setAttribute("aria-label", "old");
        mod.renumber(s, 1);
        return { spoken: read(0).label, second: read(1), third: read(2), at: mod.indexOfId(s, "i2"), none: mod.indexOfId(s, "x") };
        """,
    )
    assert shown["spoken"] == "ui.label.queue.item"  # the boxes before quote the new total
    assert (shown["second"]["number"], shown["second"]["index"]) == ("2", "1")
    assert (shown["third"]["number"], shown["third"]["index"]) == ("3", "2")
    assert (shown["at"], shown["none"]) == (2, -1)


@needs_node
def test_a_change_of_an_image_or_of_its_boxes_draws_its_box_again():
    shown = dom_run(
        MODULE,
        QUEUE
        + """
        mod.setBoxes(s, "i1", { boxes: 3, complete: false, status: "in_progress" });
        const boxes = read(0);
        mod.patchImage(s, "i1", { label: { class_id: "c1", source: "person" } });
        mod.setClasses(s, [{ id: "c1", name: "Dent", color: "#0c0" }]);
        return { boxes, labeled: read(0), colour: boxOf(0).style.getPropertyValue("--c") };
        """,
    )
    assert shown["boxes"]["boxes"] == "3" and shown["boxes"]["labeled"]
    assert shown["labeled"]["labeled"] and shown["colour"] == "#0c0"


@needs_node
def test_a_strip_that_starts_further_in_the_list_gives_positions_of_the_whole_list():
    shown = dom_run(
        MODULE,
        QUEUE.replace("start: 0, total: 2", "start: 100, total: 300").replace(
            "buildBox(s, image, index)", "buildBox(s, image, 100 + index)"
        )
        + """
        mod.renumber(s, 101);
        return { at: mod.indexOfId(s, "i2"), item: mod.itemAt(s, 101).id, before: mod.itemAt(s, 99), box: mod.boxAt(s, 100) === boxOf(0), past: mod.boxAt(s, 102), second: read(1) };
        """,
    )
    assert (shown["at"], shown["item"], shown["before"], shown["box"], shown["past"]) == (
        101,
        "i2",
        None,
        True,
        None,
    )
    assert (shown["second"]["number"], shown["second"]["index"]) == ("102", "101")
