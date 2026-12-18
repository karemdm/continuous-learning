# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("components", "label-queue.js")

# a list of three images, read in one page; `leave` says whether the screen lets the person move on
QUEUE = """
const asked = [];
globalThis.fetch = async (url) => {
  asked.push(decodeURIComponent(String(url)));
  const items = ["a", "b", "c"].map((id) => ({ id, name: `${id}.jpg`, label: null, thumb: `/t/${id}` }));
  return { ok: true, status: 200, json: async () => ({ items, total: 3 }), headers: new Headers() };
};
let leave = true;
const shown = [];
const queue = mod.createLabelQueue({ projectId: "p1", signal: new AbortController().signal, classes: [], onSelect: (index) => shown.push(index), onChange() {}, canLeave: () => leave });
document.body.append(queue.element);
await queue.reload({ kind: "all", classIds: [] });
"""


@needs_node
def test_the_queue_can_be_scoped_by_extra_query_parameters():
    shown = dom_run(
        MODULE,
        QUEUE
        + """
        await queue.setScope({ task: "3", tags: ["red", "big"] });
        return asked.at(-1).split("&").filter((part) => part.startsWith("task=") || part.startsWith("tags="));
        """,
    )
    assert shown == ["task=3", "tags=red", "tags=big"]  # a list gives one parameter per value


@needs_node
def test_changing_image_keeps_a_polygon_being_drawn():
    shown = dom_run(
        MODULE,
        QUEUE
        + """
        leave = false;
        const kept = [await queue.move(1), await queue.goTo(2), queue.index()];
        queue.element.querySelectorAll(".queue-item")[2].click();
        const clicked = queue.index();
        leave = true;
        const moved = [await queue.move(1), queue.index()];
        return { kept, clicked, moved };
        """,
    )
    assert shown == {"kept": [False, False, 0], "clicked": 0, "moved": [True, 1]}


def test_the_screen_of_shapes_asks_before_it_leaves_a_polygon_being_drawn():
    # the wiring inside the whole screen of boxes and shapes, which does not run in Node
    nav = read_static("js", "components", "boxes", "box-nav.js")
    assert 'showToast(t("ui.shapes.draft_open")' in nav
    assert "canLeave: () => canLeave(s)" in read_static("js", "components", "boxes", "box-build.js")


@needs_node
def test_the_heading_of_the_list_names_the_mode_on_screen():
    shown = dom_run(
        MODULE,
        """
        return ["to_label", "review", "labeled", "status", "checking", "issues", "all"]
          .map((kind) => mod.queueTitle({ kind })).concat(mod.queueTitle(null));
        """,
    )
    assert shown == [
        "ui.label.queue.title",
        "ui.label.queue.title_review",
        "ui.label.queue.title_labeled",
        "ui.label.queue.title_status",
        "ui.label.queue.title_check",
        "ui.label.queue.title_issues",
        "ui.label.queue.title",
        "ui.label.queue.title",
    ]
