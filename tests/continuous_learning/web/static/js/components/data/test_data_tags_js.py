from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "data", "data-tags.js")

PAGE = """
globalThis.CSS = { escape: (v) => String(v) };
const requests = [];
globalThis.fetch = async (url, init = {}) => {
  requests.push({ url: String(url), method: init.method ?? "GET",
    body: init.body ? JSON.parse(init.body) : null });
  const data = String(url).includes("/tags") ? { tags: [{ name: "night", count: 2 }], names: ["night"] } : {};
  return { ok: true, status: 200, json: async () => data, headers: new Headers() };
};
const root = document.createElement("div");
const filters = document.createElement("div");
filters.id = "data-class-filters";
const row = document.createElement("div");
row.className = "data-filter-row";
const legend = document.createElement("div");
row.append(legend);
filters.append(row);
const bar = document.createElement("div");
bar.id = "selection-bar";
const remove = document.createElement("button");
remove.id = "selection-remove";
bar.append(remove);
const more = document.createElement("ul");
more.id = "selection-more-list";
bar.append(more);
root.append(filters, bar);
const scopes = [];
let selected = [];
const cell = (id) => {
  const node = document.createElement("div");
  node.setAttribute("data-id", id);
  return node;
};
const grid = document.createElement("div");
const cells = { i1: cell("i1"), i2: cell("i2") };
grid.append(cells.i1, cells.i2);
const images = [{ id: "i1", tags: [] }, { id: "i2", tags: ["Night"] }];
const s = {
  project: { id: "p1", type: "classification" },
  q: (selector) => root.querySelector(selector),
  legend: { element: legend },
  tags: { names: [], mode: "any" },
  marks: { flagged: false, checked: null, issues: false, notes: false },
  scope: { task: null, job: null }, ids: [], nameText: "", order: { key: "added", descending: false },
  grid: { element: grid, setScope: (q) => scopes.push(q), readSelected: async () => selected,
    loadedImages: () => images },
};
const dialog = () => document.querySelector("dialog");
const settle = async () => { for (let i = 0; i < 6; i++) { await tick(); } };
"""


@needs_node
def test_the_filter_and_the_tags_button_are_built_and_the_filter_narrows_the_grid():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.buildTags(s);
        const order = more.children.map((node) => node.children[0].id);
        const inRow = row.children.length;
        mod.setTags(s, { names: ["night"], mode: "all" });
        const query = scopes.at(-1);
        mod.clearTags(s);
        return { order, inRow, query, after: s.tags, last: scopes.at(-1) };
        """,
    )
    assert shown["order"] == ["selection-tags"]
    assert shown["inRow"] == 2
    assert shown["query"]["tag"] == ["night"]
    assert shown["after"] == {"names": [], "mode": "any"}
    assert "tag" not in shown["last"]


@needs_node
def test_a_change_of_tags_is_written_into_the_images_and_their_tiles():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.buildTags(s);
        mod.onTagChange(s, { kind: "add", ids: ["i1"], name: "dawn" });
        const first = [images[0].tags, cells.i1.querySelector(".thumb-tags-name")?.textContent,
          scopes.length];
        s.tags = { names: ["Night"], mode: "any" };
        mod.onTagChange(s, { kind: "rename", name: "night", to: "evening" });
        return { first, tags: images.map((i) => i.tags), chosen: s.tags.names, scopes: scopes.length,
                 chip: cells.i2.querySelector(".thumb-tags-name")?.textContent };
        """,
    )
    assert shown["first"] == [["dawn"], "dawn", 0]
    assert shown["tags"] == [["dawn"], ["evening"]]
    assert shown["chosen"] == ["evening"]
    assert shown["scopes"] == 1 and shown["chip"] == "evening"


@needs_node
def test_the_tags_button_explains_how_to_start_or_opens_the_editor_of_the_selection():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.buildTags(s);
        const button = root.querySelector("#selection-tags");
        button.click();
        await settle();
        const empty = dialog().querySelector(".tags-no-selection")?.textContent;
        document.querySelectorAll("dialog").forEach((d) => d.remove());
        selected = [images[0]];
        button.click();
        await settle();
        return { empty, title: dialog().querySelector(".dialog-title").textContent,
                 input: Boolean(dialog().querySelector(".tag-input")) };
        """,
    )
    assert shown == {"empty": "ui.tags.no_selection", "title": "ui.tags.dialog_title", "input": True}


@needs_node
def test_the_viewer_panel_shows_the_tags_of_the_image_in_view():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const panel = mod.lightboxTags(s);
        panel.show(images[1]);
        await settle();
        const withImage = panel.element.textContent;
        panel.show(null);
        return { label: panel.element.getAttribute("aria-label"), withImage,
          none: panel.element.textContent };
        """,
    )
    assert shown["label"] == "ui.tags.title"
    assert "Night" in shown["withImage"] and "Night" not in shown["none"]
