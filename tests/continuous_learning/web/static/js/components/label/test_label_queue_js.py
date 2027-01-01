# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("components", "label", "label-queue.js")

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


@needs_node
def test_a_reload_reads_the_list_only_once_the_labels_sent_are_saved():
    """Labeled opened right after labelling waits for the last saves before reading the list."""
    shown = dom_run(
        MODULE,
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          return { ok: true, status: 200, json: async () => ({ items: [], total: 0 }), headers: new Headers() };
        };
        let saved;
        const saving = new Promise((done) => { saved = done; });
        const queue = mod.createLabelQueue({ projectId: "p1", signal: new AbortController().signal, classes: [], onSelect() {}, onChange() {}, settle: () => saving });
        document.body.append(queue.element);
        const reading = queue.reload({ kind: "labeled", classIds: [] });
        await new Promise((done) => setTimeout(done, 20));
        const early = asked.length;
        saved();
        await reading;
        return { early, after: asked.length };
        """,
    )
    assert shown == {"early": 0, "after": 1}


def test_the_label_screen_reloads_its_list_after_its_writes():
    # the wiring inside the whole Label screen, which does not run in Node
    init = read_static("js", "components", "label", "label-init.js")
    assert "settle: () => s.session.settled()," in init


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
        return ["to_label", "review", "labeled", "status", "checking", "issues", "all", "class"]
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
        "ui.label.queue.title_all",
        "ui.label.queue.title_labeled",
        "ui.label.queue.title",
    ]


# a list of 1000 images read by pages of whatever the queue asks
LONG = """
const asked = [];
globalThis.fetch = async (url) => {
  const query = new URL(String(url), "http://x").searchParams;
  asked.push(query.get("around") ? `${query.get("around")}-${query.get("offset")}` : Number(query.get("offset")));
  const near = query.get("around");
  const from = near ? Math.max(0, Number(near.slice(1)) - Number(query.get("offset"))) : Number(query.get("offset"));
  const items = Array.from({ length: Math.max(0, Math.min(Number(query.get("limit")), 1000 - from)) }, (_, at) => ({ id: `i${from + at}`, name: `${from + at}.jpg`, label: null }));
  return { ok: true, status: 200, json: async () => ({ items, total: 1000, offset: from }), headers: new Headers() };
};
const queue = mod.createLabelQueue({ projectId: "p1", signal: new AbortController().signal, classes: [], onSelect() {}, onChange() {} });
document.body.append(queue.element);
await queue.reload({ kind: "all", classIds: [] });
const strip = () => [...queue.element.querySelectorAll(".queue-item")].map((box) => Number(box.dataset.index));
"""


@needs_node
def test_a_far_position_reads_only_the_page_around_it_and_the_strip_grows_back_from_there():
    shown = dom_run(
        MODULE,
        LONG
        + """
        await queue.goTo(999);
        const last = { asked: asked.slice(1), index: queue.index(), id: queue.current().id, strip: [strip()[0], strip().at(-1), strip().length] };
        asked.length = 0;
        await queue.move(-1);
        await queue.goTo(800);
        const back = { asked: [...asked], index: queue.index(), first: strip()[0], item: queue.itemAt(800).id };
        asked.length = 0;
        await queue.goTo(0);
        return { last, back, first: { asked: [...asked], index: queue.index(), strip: strip().length } };
        """,
    )
    assert shown["last"] == {"asked": [949], "index": 999, "id": "i999", "strip": [949, 999, 51]}
    assert shown["back"]["asked"] == [749] and shown["back"]["first"] == 749  # one page before the strip
    assert (shown["back"]["index"], shown["back"]["item"]) == (800, "i800")
    assert shown["first"] == {
        "asked": [0],
        "index": 0,
        "strip": 200,
    }  # far again: a new stretch from the start


@needs_node
def test_a_reload_that_keeps_an_image_reads_only_the_page_around_it():
    shown = dom_run(
        MODULE,
        LONG
        + """
        asked.length = 0;
        await queue.reload({ kind: "all", classIds: [] }, { id: "i700", index: 0 });
        return { asked: [...asked], index: queue.index(), id: queue.current().id, first: strip()[0] };
        """,
    )
    assert shown == {"asked": ["i700-50"], "index": 700, "id": "i700", "first": 650}


@needs_node
def test_an_image_opens_by_its_id_near_or_far_and_the_path_of_the_list_carries_its_filter():
    shown = dom_run(
        MODULE,
        LONG
        + """
        asked.length = 0;
        const near = [await queue.openId("i3"), queue.index(), asked.length];
        const far = [await queue.openId("i900"), queue.index(), queue.current().id, [...asked]];
        return { near, far, path: queue.path(250, 500, "i900") };
        """,
    )
    assert shown["near"] == [True, 3, 0]  # a loaded image reads nothing
    assert shown["far"] == [True, 900, "i900", ["i900-50"]]  # a far one: only the page around it
    assert shown["path"].startswith("/api/projects/p1/images?offset=250&limit=500&around=i900&state=all")
