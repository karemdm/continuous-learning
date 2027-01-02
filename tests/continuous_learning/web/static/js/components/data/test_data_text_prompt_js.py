from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "data", "data-text-prompt.js")

PAGE = """
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const requests = [];
let consentFirst = false;
let envs = null;
let selectedImages = [{ id: "i1", status: "to_label" }, { id: "i2", status: null }];
const DONE = { id: "j5", kind: "text_prompt", state: "done", result: { suggested: 2, labeled: 1 } };
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), method: init.method ?? "GET", body });
  if (body && consentFirst && !body.consent) {
    const params = { component: "owlv2", variant: "text-vocab + text-merges", bytes: 1584581,
      licence: "Apache-2.0" };
    return { ok: false, status: 409, headers: new Headers(),
      json: async () => ({ code: "weights_consent_required", params, detail: "consent" }) };
  }
  if (String(url) === "/api/envs") {
    return { ok: true, status: 200, headers: new Headers(), json: async () => envs };
  }
  const answer = body ? { ...DONE, state: "queued" } : DONE;
  return { ok: true, status: 202, headers: new Headers(), json: async () => answer };
};
const root = document.createElement("div");
const bar = document.createElement("div");
bar.id = "selection-bar";
const removeButton = document.createElement("button");
removeButton.id = "selection-remove";
bar.append(removeButton);
root.append(bar);
for (const id of ["data-trash", "data-empty-trash"]) {
  const node = document.createElement("div");
  node.id = id;
  root.append(node);
}
const calls = [];
const s = {
  project: { id: "p1", type: "detection" },
  classes: [{ id: "c001", name: "person" }, { id: "c002", name: "dog" }, { id: "c003", name: "7" }],
  q: (selector) => root.querySelector(selector),
  filter: { kind: "all", classIds: [] },
  grid: { readSelected: async () => selectedImages, reload: (f) => calls.push(["grid.reload", f]) },
  scope: { task: null, job: null },
  taskPanel: { reload: () => calls.push(["taskPanel.reload"]) },
  reviewFilter: { setCounts: () => {} },
  referenceBar: { reload: () => calls.push(["referenceBar.reload"]) },
  learn: { refresh: () => calls.push(["learn.refresh"]) },
  signal: new AbortController().signal,
};
mod.buildTextPrompt(s);
const dialog = () => document.querySelector("dialog");
const settle = async () => { for (let i = 0; i < 12; i++) { await tick(); } };
const open = () => root.querySelector("#selection-text-prompt").click();
const confirm = () => dialog().querySelector(".dialog-foot .btn-primary");
const field = (id) => dialog().querySelector(`#text-prompt-${id}`);
const opened = async () => { open(); await settle(); };
"""


@needs_node
def test_each_class_starts_with_its_name_and_the_texts_go_with_the_selected_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const order = bar.children.map((node) => node.id);
        await opened();
        const starts = [field("c001").value, field("c002").value, field("c003").value];
        field("c001").value = " a person walking ";
        field("c002").value = "";
        confirm().click();
        await settle();
        await new Promise((resolve) => setTimeout(resolve, 50));
        await settle();
        await opened();
        const again = [field("c001").value, field("c002").value];
        return { order, starts, again, request: requests.find((r) => r.body), toast: toasts.textContent,
                 calls: calls.map((c) => c[0]) };
        """,
    )
    assert shown["order"] == ["selection-text-prompt", "selection-remove"]
    assert shown["starts"] == ["person", "dog", ""]  # a class named only by a number starts empty
    assert shown["request"]["url"] == "/api/projects/p1/types/detection/suggestions/text"
    assert shown["request"]["body"] == {
        "image_ids": ["i1", "i2"],
        "texts": {"c001": "a person walking", "c002": "", "c003": ""},
    }
    assert shown["again"] == ["a person walking", ""]
    assert "ui.data.text_prompt.queued" in shown["toast"]


@needs_node
def test_a_download_is_asked_first_and_sent_again_with_consent():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        consentFirst = true;
        await opened();
        confirm().click();
        await settle();
        const asked = dialog().textContent;
        dialog().querySelector(".dialog-foot .btn-primary").click();
        await settle();
        return { asked, bodies: requests.filter((r) => r.body).map((r) => r.body.consent ?? false) };
        """,
    )
    assert "ui.data.text_prompt.consent_accept" in shown["asked"]
    assert shown["bodies"] == [False, True]


@needs_node
def test_no_text_keeps_the_dialog_open_and_sends_nothing():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await opened();
        field("c001").value = "  ";
        field("c002").value = "";
        field("c003").value = "";
        confirm().click();
        await settle();
        return { open: Boolean(dialog()), error: dialog().querySelector(".field-error").textContent,
                 requests: requests.filter((r) => r.body).length };
        """,
    )
    assert shown == {"open": True, "error": "ui.data.text_prompt.empty", "requests": 0}


@needs_node
def test_a_project_that_is_not_of_boxes_has_no_button_and_a_remembered_text_wins():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const other = document.createElement("div");
        const otherBar = document.createElement("div");
        otherBar.id = "selection-bar";
        other.append(otherBar);
        const project = { id: "p2", type: "classification" };
        mod.buildTextPrompt({ ...s, project, q: (x) => other.querySelector(x) });
        const texts = mod.startingTexts(s.classes, { c002: "a puppy", c009: "gone" });
        return { none: otherBar.children.length, texts };
        """,
    )
    assert shown == {"none": 0, "texts": {"c001": "person", "c002": "a puppy", "c003": ""}}


@needs_node
def test_only_the_unlabeled_images_are_named_sent_and_the_rest_is_said_to_be_left_out():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        selectedImages = [{ id: "i1", status: "to_label" }, { id: "i2", status: "complete" },
                          { id: "i3", status: "in_progress" }];
        await opened();
        const text = dialog().textContent;
        field("c001").value = "a person";
        confirm().click();
        await settle();
        return { text, body: requests.find((r) => r.body).body.image_ids };
        """,
    )
    assert "ui.data.text_prompt.title" in shown["text"]
    assert "ui.data.text_prompt.skipped" in shown["text"]
    assert shown["body"] == ["i1"]


@needs_node
def test_when_every_selected_image_is_labeled_the_dialog_says_so_and_has_no_fields():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        selectedImages = [{ id: "i1", status: "complete" }];
        await opened();
        return { text: dialog().textContent, fields: dialog().querySelectorAll("input").length };
        """,
    )
    assert "ui.data.text_prompt.none" in shown["text"]
    assert shown["fields"] == 0


@needs_node
def test_a_missing_component_is_said_before_the_click_with_the_link_and_clear_all_empties_the_texts():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        envs = { ml: { extras: [{ id: "sam" }] } };
        await opened();
        const notice = dialog().querySelector(".field-error");
        const link = notice.querySelector("a");
        dialog().querySelector("#text-prompt-clear").click();
        return { text: notice.textContent, href: link.getAttribute("href"),
                 values: [field("c001").value, field("c002").value] };
        """,
    )
    assert "ui.data.text_prompt.missing" in shown["text"]
    assert shown["href"] == "#/settings/components"
    assert shown["values"] == ["", ""]
