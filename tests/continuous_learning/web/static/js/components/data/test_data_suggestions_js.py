# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "data", "data-suggestions.js")

PAGE = """
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const requests = [];
let FIELD = "boxes";
const BOXES = { i1: [{ id: "s1" }, { id: "s2" }], i2: [], i3: [{ id: "s3" }] };
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  const path = String(url);
  requests.push([init.method ?? "GET", path, body]);
  const image = path.split("/suggestions/")[1]?.split("/")[0];
  const json = path.endsWith("/undo-likely") ? { undone: body.images.length, skipped: [] }
    : path.endsWith("/review") ? { rev: body.rev + 1 }
    : path.includes("/suggestions/") ? { rev: 4, run: "r1", [FIELD]: BOXES[image] ?? [], [FIELD === "boxes" ? "masks" : "boxes"]: [] } : {};
  return { ok: true, status: 200, headers: new Headers(), json: async () => json };
};
const root = document.createElement("div");
const bar = document.createElement("div");
bar.id = "selection-bar";
const removeButton = document.createElement("button");
removeButton.id = "selection-remove";
bar.append(removeButton);
root.append(bar);
for (const id of ["data-trash", "data-empty-trash"]) {
  const button = document.createElement("button");
  button.id = id;
  root.append(button);
}
const removed = [];
const make = (type, kind = "review") => ({
  project: { id: "p1", type },
  q: (selector) => root.querySelector(selector),
  filter: { kind, classIds: [] },
  grid: { selectedIds: () => ["i1", "i2", "i3"], readSelected: async () => [{ id: "i1" }, { id: "i2" }, { id: "i3" }],
    removeIds: (ids) => removed.push(...ids), reload() {} },
  scope: { task: null, job: null },
  taskPanel: { reload() {} },
  reviewFilter: { setCounts() {}, setLikely() {} },
  referenceBar: { reload() {} },
  learn: { refresh() {} },
  signal: new AbortController().signal,
});
const settle = async () => { for (let i = 0; i < 30; i++) { await tick(); } };
"""


@needs_node
def test_the_button_is_for_boxes_and_shapes_and_shows_in_suggestions_to_review():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.buildSuggestionAnswers(make("classification"));
        const none = root.querySelector("#selection-suggestions");
        const s = make("detection", "labeled");
        mod.buildSuggestionAnswers(s);
        const shapes = make("segmentation");
        mod.buildSuggestionAnswers(shapes);
        shapes.q("#selection-suggestions").remove();
        const button = root.querySelector("#selection-suggestions");
        mod.paintSuggestionAnswers(s);
        const labeled = button.hidden;
        s.filter.kind = "review";
        mod.paintSuggestionAnswers(s);
        return [none, bar.children.map((node) => node.id), labeled, button.hidden];
        """,
    )
    assert shown == [None, ["selection-suggestions", "selection-remove"], True, False]


@needs_node
def test_accept_answers_every_suggested_box_of_each_image_in_one_batch_write_and_undo_takes_them_back():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = make("detection");
        mod.buildSuggestionAnswers(s);
        root.querySelector("#selection-suggestions").click();
        const title = document.querySelector(".dialog-title").textContent;
        document.querySelector(".dialog-foot .btn-primary").click();
        await settle();
        const writes = requests.filter(([method]) => method === "POST").map(([, path, body]) => [path.split("/").slice(-2).join("/"), body]);
        const toast = toasts.textContent;
        toasts.querySelector("button")?.click();
        await settle();
        return { title, writes, removed, toast, undo: requests.find(([, path]) => path.endsWith("/undo-likely"))?.[2] };
        """,
    )
    assert shown["title"] == "ui.data.suggestions.title"
    assert shown["writes"] == [
        [
            "i1/review",
            {
                "rev": 4,
                "ops": [{"id": "s1", "action": "accept"}, {"id": "s2", "action": "accept"}],
                "batch": True,
                "run": "r1",
            },
        ],
        ["i3/review", {"rev": 4, "ops": [{"id": "s3", "action": "accept"}], "batch": True, "run": "r1"}],
    ]
    assert shown["removed"] == ["i1", "i3"]
    assert "ui.data.suggestions.accepted" in shown["toast"]
    assert "ui.data.suggestions.left" in shown["toast"]  # i2 had no suggestion
    assert shown["undo"] == {"images": [{"image_id": "i1", "rev": 5}, {"image_id": "i3", "rev": 5}]}


@needs_node
def test_reject_is_not_a_batch_write():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = make("detection");
        mod.buildSuggestionAnswers(s);
        root.querySelector("#selection-suggestions").click();
        [...document.querySelectorAll(".dialog-foot .btn")].find((b) => b.textContent === "ui.data.suggestions.reject").click();
        await settle();
        return requests.filter(([method]) => method === "POST").map(([, , body]) => [body.batch, body.ops[0].action]);
        """,
    )
    assert shown == [[False, "reject"], [False, "reject"]]


@needs_node
def test_masks_and_more_than_three_hundred_suggestions_are_all_answered():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        FIELD = "masks";
        BOXES.i1 = Array.from({ length: 450 }, (_, n) => ({ id: `m${n}` }));
        const s = make("segmentation");
        mod.buildSuggestionAnswers(s);
        root.querySelector("#selection-suggestions").click();
        document.querySelector(".dialog-foot .btn-primary").click();
        await settle();
        return requests.filter(([method]) => method === "POST" && !String(method).includes("undo")).map(([, path, body]) => [path.split("/").slice(-2).join("/"), body.ops.length]);
        """,
    )
    assert shown == [["i1/review", 450], ["i3/review", 1]]
