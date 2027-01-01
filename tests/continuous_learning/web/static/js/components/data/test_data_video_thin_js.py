# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "data", "data-video-thin.js")

PAGE = """
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const requests = [];
let refuse = false;
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), body });
  if (refuse) {
    return { ok: false, status: 409, headers: new Headers(),
      json: async () => ({ code: "project_busy", params: {}, detail: "A job is running" }) };
  }
  let answer = {};
  if (String(url).endsWith("/keep-one-in")) {
    const left = body.every === 2 ? 2 : 1;
    answer = { videos: 1, frames: 4, kept: 4 - left, left_out: left, ids: body.apply ? ["i2", "i4"].slice(0, left) : [] };
  } else if (String(url).endsWith("/restore")) {
    answer = { ids: body.ids };
  }
  return { ok: true, status: 200, headers: new Headers(), json: async () => answer };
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
const calls = [];
let selected = [{ id: "i1", video: { id: "v", frame: 0, time: 0 } }, { id: "i2", video: { id: "v", frame: 10, time: 1 } }];
const s = {
  project: { id: "p1", type: "classification" },
  q: (selector) => root.querySelector(selector),
  info: { selected: 2 },
  filter: { kind: "all", classIds: [] },
  grid: { selectedIds: () => ["i1", "i2", "i3", "i4"], selectedImages: () => selected, reload: () => calls.push("grid.reload"),
          clearSelection: () => calls.push("clear") },
  scope: { task: null, job: null },
  taskPanel: { reload: () => {} },
  reviewFilter: { setCounts: () => {} },
  referenceBar: { reload: () => {} },
  learn: { refresh: () => {} },
  signal: new AbortController().signal,
};
mod.buildKeepOneIn(s);
const dialog = () => document.querySelector("dialog");
const settle = async () => { for (let i = 0; i < 6; i++) { await tick(); } };
const confirm = () => dialog().querySelector(".dialog-foot .btn-primary");
"""


@needs_node
def test_the_button_shows_only_for_frames_of_a_video_or_a_selection_not_read_yet():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const button = root.querySelector("#selection-thin");
        const seen = [];
        mod.paintKeepOneIn(s); seen.push(button.hidden);
        selected = [{ id: "i9" }]; s.info.selected = 1; mod.paintKeepOneIn(s); seen.push(button.hidden);
        s.info.selected = 50; mod.paintKeepOneIn(s); seen.push(button.hidden);
        s.info.selected = 0; selected = []; mod.paintKeepOneIn(s); seen.push(button.hidden);
        return { order: bar.children.map((node) => node.id), seen };
        """,
    )
    assert shown["order"] == ["selection-thin", "selection-remove"]
    assert shown["seen"] == [False, True, False, True]


@needs_node
def test_the_dialog_counts_first_then_excludes_and_undo_restores():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const view = mod.openKeepOneIn(s);
        await settle();
        const first = { sent: requests[0].body, status: view.status.textContent, label: confirm().textContent, off: confirm().disabled };
        view.input.value = "2";
        await mod.recount(view);
        const label = confirm().textContent;
        confirm().click();
        await settle();
        const applied = requests.find((r) => r.body?.apply).body;
        const done = toasts.textContent;
        toasts.querySelector("button").click();
        await settle();
        return { first, label, applied, restore: requests.find((r) => r.url.endsWith("/restore")), calls, done, toasts: toasts.textContent };
        """,
    )
    assert shown["first"] == {
        "sent": {"ids": ["i1", "i2", "i3", "i4"], "every": 3},
        "status": "ui.data.thin.count",
        "label": "ui.data.thin.confirm",
        "off": False,
    }
    assert shown["label"] == "ui.data.thin.confirm"
    assert shown["applied"] == {"ids": ["i1", "i2", "i3", "i4"], "every": 2, "apply": True}
    assert shown["restore"]["url"] == "/api/projects/p1/images/restore"
    assert shown["restore"]["body"] == {"ids": ["i2", "i4"]}
    assert "clear" in shown["calls"] and "grid.reload" in shown["calls"]
    assert "ui.data.thin.done" in shown["done"] and "ui.data.thin.undone" in shown["toasts"]


@needs_node
def test_a_wrong_n_asks_nothing_and_no_frame_of_a_video_says_so():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const view = mod.openKeepOneIn(s);
        await settle();
        const before = requests.length;
        view.input.value = "1";
        await mod.recount(view);
        return { asked: requests.length - before, status: view.status.textContent, off: confirm().disabled,
                 invalid: view.input.getAttribute("aria-invalid"),
                 none: mod.countText({ videos: 0, frames: 0, kept: 0, left_out: 0 }) };
        """,
    )
    assert shown == {
        "asked": 0,
        "status": "ui.data.thin.invalid",
        "off": True,
        "invalid": "true",
        "none": "ui.data.thin.none",
    }


@needs_node
def test_a_refusal_keeps_the_dialog_open_with_the_reason():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const view = mod.openKeepOneIn(s);
        await settle();
        refuse = true;
        const kept = await mod.applyKeepOneIn(view);
        return { kept, failure: view.failure.textContent, open: dialog() !== null };
        """,
    )
    assert shown == {"kept": False, "failure": "A job is running", "open": True}
