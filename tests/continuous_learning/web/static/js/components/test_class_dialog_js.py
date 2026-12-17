from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "class-dialog.js")

SETUP = """
const classes = [
  { id: "c1", name: "Cat", color: "#ff0000" },
  { id: "c2", name: "Dog", color: "#00ff00" },
];
const picked = [];
const dialog = () => document.body.querySelector("dialog");
const open = (over = {}) => mod.openClassDialog({
  projectId: "p1", title: "Pick a class", classes, counts: { c1: 4 },
  describe: (item, count) => `${item.name} (${count})`, onPick: (item) => picked.push(item.id), ...over,
});
"""


@needs_node
def test_the_dialog_has_the_title_the_notes_and_one_option_per_class():
    script = (
        SETUP
        + """
    open({ notes: ["First note", "Second note"] });
    return {
      title: dialog().querySelector(".dialog-title").textContent,
      notes: [...dialog().querySelectorAll("p.muted")].map((p) => p.textContent),
      options: [...dialog().querySelectorAll(".picker-option")].map((o) => o.dataset.id),
      labels: [...dialog().querySelectorAll(".picker-option")].map((o) => o.getAttribute("aria-label")),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "title": "Pick a class",
        "notes": ["First note", "Second note"],
        "options": ["c1", "c2"],
        "labels": ["Cat (4)", "Dog (0)"],
    }


@needs_node
def test_picking_a_class_closes_the_dialog_and_hands_the_class_over():
    script = (
        SETUP
        + """
    open();
    dialog().querySelector('.picker-option[data-id="c2"]').click();
    return { picked, gone: dialog() === null };
    """
    )
    assert dom_run(MODULE, script) == {"picked": ["c2"], "gone": True}


@needs_node
def test_the_recent_classes_of_the_project_are_offered_first_when_there_are_many_classes():
    script = (
        SETUP
        + """
    const many = Array.from({ length: 12 }, (_, i) => ({ id: `k${i}`, name: `Class ${i}`,
      color: "#112233" }));
    localStorage.setItem("cl.recent_p1", JSON.stringify(["k5", "k2"]));
    open({ classes: many });
    return [...dialog().querySelectorAll(".picker-recent-item")].map((b) => b.textContent);
    """
    )
    found = dom_run(MODULE, script)
    assert found == ["⇧1Class 5", "⇧2Class 2"]


@needs_node
def test_the_dialog_keeps_its_close_button_and_leaving_picks_nothing():
    script = (
        SETUP
        + """
    open();
    const foot = [...dialog().querySelectorAll(".dialog-foot .btn")];
    foot[0].click();
    await tick();
    return { foot: foot.map((b) => b.textContent), picked, gone: dialog() === null };
    """
    )
    assert dom_run(MODULE, script) == {"foot": ["ui.close"], "picked": [], "gone": True}
