from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "curation", "curation-gallery.js")


@needs_node
def test_the_gallery_steps_to_the_previous_and_next_group_and_stops_at_either_end():
    # [ and ] go to the previous and next cluster or region
    code = "[stepGroup([0, 1, 2], 1, -1), stepGroup([0, 1, 2], 1, 1), stepGroup([0, 1, 2], 0, -1), "
    code += 'stepGroup(["r1", "r2"], "r2", 1), stepGroup([0, 1], 5, 1)]'
    module = ("components", "curation", "curation-gallery.js")
    assert node_json(module, "stepGroup", code) == [0, 2, None, None, None]


GALLERY = """
globalThis.fetch = async () => ({
  status: 200,
  ok: true,
  headers: { get: () => null },
  json: async () => ({
    total: 3,
    items: ["a", "b", "c"].map((id) => ({ id, name: id, width: 10, height: 10 })),
  }),
});
window.addEventListener = () => {};
window.removeEventListener = () => {};
globalThis.getComputedStyle = () => ({
  getPropertyValue: () => "",
  gridTemplateColumns: "1fr 1fr 1fr",
  rowGap: "0px",
});
const moves = [];
const s = {
  project: { id: "p", type: "classification" },
  classes: [],
  ids: ["a", "b", "c"],
  check: "leaks",
  source: "Cluster 1",
  summary: { taught: 1, measure: 0, in_progress: 0, unlabeled: 2 },
  element: document.createElement("div"),
  map: { m: { data: { clusters: [{ id: 0 }, { id: 1 }, { id: 2 }] } } },
  regions: [],
  findingCache: { language: "en", found: new Map() },
};
const hooks = {
  selectGroup: async (group) => moves.push(group.id),
  closed: () => moves.push("closed"),
  reload: async () => {},
  clear: () => moves.push("cleared"),
  saveRegion: () => {},
};
const key = (g, name) => {
  const event = new Event("keydown", { bubbles: true, cancelable: true });
  event.key = name;
  g.dialog.dispatchEvent(event);
  return event.defaultPrevented;
};
"""


@needs_node
def test_the_gallery_opens_with_the_whole_group_ticked_and_its_bar_acts_on_the_ticked_images():
    shown = dom_run(
        MODULE,
        GALLERY
        + """
        const g = mod.openGallery(s, hooks, { kind: "cluster", id: 1 });
        await tick(); await tick();
        const label = g.bar.element.children[1].textContent;
        return {
          open: g.dialog.open,
          inBody: document.body.contains(g.dialog),
          selected: g.grid.selectedIds(),
          bar: g.bar.element.hidden,
          label,
          title: g.title.textContent,
          sizes: g.sizes.querySelectorAll("button").map((b) => b.getAttribute("aria-pressed")),
          chips: g.chips.querySelectorAll("button").map((b) => b.disabled),
          stored: s.gallery === g,
        };
        """,
    )
    assert shown["open"] is True and shown["inBody"] is True and shown["stored"] is True
    assert shown["selected"] == ["a", "b", "c"] and shown["bar"] is False
    assert shown["label"] == "ui.curation.label_n"
    assert shown["title"] == "ui.curation.gallery.title"
    assert shown["sizes"] == ["false", "false", "true"]
    assert shown["chips"] == [False, True, True, False]


@needs_node
def test_the_bracket_keys_step_between_groups_and_the_buttons_stop_at_either_end():
    shown = dom_run(
        MODULE,
        GALLERY
        + """
        const g = mod.openGallery(s, hooks, { kind: "cluster", id: 1 });
        await tick();
        const prevented = [key(g, "["), key(g, "x")];
        await tick(); await tick();
        const afterBack = [g.group.id, g.previous.disabled, g.next.disabled];
        key(g, "]"); key(g, "]");
        await tick(); await tick();
        const arrows = [g.previous.hidden, g.next.hidden];
        const stepped = moves.slice();
        g.dialog.close();
        const picked = mod.openGallery(s, hooks, null);
        await tick();
        const end = [g.group.id, g.previous.disabled, g.next.disabled];
        return { prevented, afterBack, end, moves: stepped, arrows,
          selection: [picked.previous.hidden, picked.next.hidden] };
        """,
    )
    assert shown["arrows"] == [False, False]
    assert shown["selection"] == [True, True]  # a drawn selection has no other group to step to
    assert shown["prevented"] == [True, False]
    assert shown["afterBack"] == [0, True, False]
    assert shown["end"] == [2, False, True]
    assert shown["moves"] == [0, 1, 2]


@needs_node
def test_closing_the_gallery_runs_the_close_hook_and_the_clear_button_closes_it_and_clears():
    shown = dom_run(
        MODULE,
        GALLERY
        + """
        const g = mod.openGallery(s, hooks, { kind: "cluster", id: 1 });
        await tick();
        g.bar.element.querySelector(".cur-clear").click();
        return { moves, open: g.dialog.open, gone: s.gallery };
        """,
    )
    assert shown["moves"] == ["closed", "cleared"]
    assert shown["open"] is False and shown["gone"] is None


@needs_node
def test_escape_in_the_gallery_clears_the_selection_and_goes_back_to_the_map_and_no_view_button_shows():
    shown = dom_run(
        MODULE,
        GALLERY
        + """
        const g = mod.openGallery(s, hooks, { kind: "cluster", id: 1 });
        await tick(); await tick();
        const view = g.bar.element.querySelectorAll(".cur-view-long").length;
        const prevented = key(g, "Escape");
        return { view, prevented, moves, open: g.dialog.open, gone: s.gallery };
        """,
    )
    assert shown["view"] == 0  # a click on an image opens it; View images would only open the first one
    assert shown["prevented"] is True
    assert shown["moves"] == ["closed", "cleared"]
    assert shown["open"] is False and shown["gone"] is None


@needs_node
def test_the_gallery_closes_when_the_address_changes_to_another_screen():
    # Open in Label sets the address; the modal gallery is not part of the page, so it must close itself
    shown = dom_run(
        MODULE,
        GALLERY
        + """
        const listeners = [];
        window.addEventListener = (type, fn, options) => listeners.push({ type, fn, options });
        const g = mod.openGallery(s, hooks, { kind: "cluster", id: 1 });
        await tick();
        const change = listeners.find((item) => item.type === "hashchange");
        change.fn();
        const inBody = document.body.contains(g.dialog);
        return { open: g.dialog.open, inBody, stored: s.gallery, aborted: g.controller.signal.aborted };
        """,
    )
    assert shown == {"open": False, "inBody": False, "stored": None, "aborted": True}


@needs_node
def test_the_gallery_of_a_type_of_boxes_draws_the_boxes_and_the_dashed_suggestions_behind_show_labels():
    shown = dom_run(
        MODULE,
        GALLERY
        + """
        s.project.type = "detection";
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          const outlines = { a: [{ class_id: "c", kind: "box", bbox: [0, 0, 1, 1] }],
            b: [{ class_id: "c", kind: "box", bbox: [0, 0, 1, 1], suggested: true }] };
          const images = [{ id: "a", name: "a", width: 10, height: 10, boxes: 1 },
            { id: "b", name: "b", width: 10, height: 10, boxes: 0,
              suggestion: { class_id: "c", level: "uncertain" } }];
          const body = String(url).includes("/outlines") ? { items: outlines } : { total: 2, items: images };
          return { status: 200, ok: true, headers: { get: () => null }, json: async () => body };
        };
        const g = mod.openGallery(s, hooks, { kind: "cluster", id: 1 });
        for (let i = 0; i < 6; i += 1) { await tick(); }
        const drawn = (id) => g.grid.element.querySelectorAll(`[data-id="${id}"] .thumb-outlines .outline`)
          .map((shape) => shape.getAttribute("class"));
        const toggle = g.head.querySelectorAll("[data-outlines-toggle]").length;
        return { a: drawn("a"), b: drawn("b"), toggle,
          asked: asked.some((url) => url.includes("/types/detection/outlines?ids=")) };
        """,
    )
    assert shown["asked"] is True and shown["toggle"] == 1
    assert shown["a"] == ["outline"] and shown["b"] == ["outline is-suggested is-likely is-frame"]


@needs_node
def test_closing_the_gallery_gives_the_focus_to_the_cluster_on_the_map_else_to_what_opened_it():
    # in Curation the cluster buttons are hidden with the map: the focus goes back to View images
    shown = dom_run(
        MODULE,
        GALLERY
        + """
        const list = document.createElement("div");
        list.className = "cur-clusters";
        const cluster = document.createElement("button");
        cluster.setAttribute("data-cluster", "1");
        list.append(cluster);
        s.element.append(list);
        const opener = document.createElement("button");
        document.body.append(s.element, opener);
        const focusAfterClose = async (hidden) => {
          s.mapRow = { hidden };
          opener.focus();
          const g = mod.openGallery(s, hooks, { kind: "cluster", id: 1 });
          await tick(); await tick();
          key(g, "Escape");
          const now = document.activeElement;
          return now === cluster ? "cluster" : now === opener ? "opener" : "other";
        };
        return [await focusAfterClose(false), await focusAfterClose(true)];
        """,
    )
    assert shown == ["cluster", "opener"]
