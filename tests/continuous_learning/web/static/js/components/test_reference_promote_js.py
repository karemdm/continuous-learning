from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "reference-promote.js")

SETUP = """
const calls = [];
const routes = {};
globalThis.fetch = async (path, init = {}) => {
  const method = init.method ?? "GET";
  calls.push({ method, path, body: init.body ? JSON.parse(init.body) : null });
  const hit = routes[`${method} ${path}`];
  const out = typeof hit === "function" ? hit() : hit;
  return {
    status: out?.status ?? 200,
    ok: (out?.status ?? 200) < 400,
    headers: { get: () => null },
    json: async () => out?.data ?? out ?? {},
  };
};
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastTexts = () => toasts.children.map((toast) => toast.textContent);
const settle = async () => { for (let i = 0; i < 6; i += 1) { await tick(); } };
const dialogOf = () => document.body.querySelector("dialog");
const press = (selector) => dialogOf().querySelector(selector).click();
const ref = (seen = false) => ({ seen });
const images = [
  { id: "a", label: null, boxes: 0, reference: ref() },
  { id: "b", label: { class_id: "c1" }, boxes: 0, reference: ref() },
  { id: "c", label: null, boxes: 2, reference: ref() },
  { id: "d", label: null, boxes: 0, reference: ref(true) },
  { id: "e", label: null, boxes: 0, reference: null },
  { id: "f", label: null, boxes: 0, reference: ref() },
];
const URL_OF = (type) => `/api/projects/p1/types/${type}/labels/promote`;
"""


@needs_node
def test_only_an_unlabelled_image_with_a_reference_still_in_the_evaluation_can_be_promoted():
    code = SETUP + "return images.map((image) => mod.canPromote(image));"
    assert dom_run(MODULE, code) == [True, False, False, False, False, True]


@needs_node
def test_with_nothing_to_promote_an_error_toast_shows_and_no_dialog_opens():
    code = (
        SETUP
        + """
        mod.startPromote({ project: { id: "p1", type: "classification" }, images: [images[1], images[4]],
          onDone() {} });
        return [dialogOf(), toastTexts().length, toastTexts()[0].includes("ui.reference.promote.none")];
        """
    )
    assert dom_run(MODULE, code) == [None, 1, True]


@needs_node
def test_confirming_sends_the_promotable_ids_and_reports_what_was_updated():
    code = (
        SETUP
        + """
        routes[`POST ${URL_OF("classification")}`] = { updated: ["a", "f"], boxes: 0 };
        const done = [];
        mod.startPromote({ project: { id: "p1", type: "classification" }, images,
          onDone: (ids) => done.push(ids) });
        const title = dialogOf().querySelector(".dialog-title").textContent;
        press(".dialog-foot .btn-primary");
        await settle();
        return { call: calls[0], done, toast: toastTexts()[0], open: dialogOf() !== null, title };
        """
    )
    result = dom_run(MODULE, code)
    assert result["call"]["body"] == {"image_ids": ["a", "f"]}
    assert result["call"]["method"] == "POST" and result["done"] == [["a", "f"]]
    assert "ui.reference.promote.done" in result["toast"] and "_boxes" not in result["toast"]
    assert result["open"] is False and result["title"] == "ui.reference.promote.title"


@needs_node
def test_a_box_type_uses_the_texts_of_boxes():
    code = (
        SETUP
        + """
        routes[`POST ${URL_OF("detection")}`] = { updated: ["a"], boxes: 3 };
        mod.startPromote({ project: { id: "p1", type: "detection" }, images: [images[0]], onDone() {} });
        const title = dialogOf().querySelector(".dialog-title").textContent;
        press(".dialog-foot .btn-primary");
        await settle();
        return [title, toastTexts()[0].includes("ui.reference.promote.done_boxes")];
        """
    )
    assert dom_run(MODULE, code) == ["ui.reference.promote.title_boxes", True]


@needs_node
def test_a_refusal_is_written_in_the_dialog_which_stays_open_and_nothing_is_reported_done():
    code = (
        SETUP
        + """
        routes[`POST ${URL_OF("classification")}`] = { status: 409, data: { code: "busy",
          detail: "no way" } };
        const done = [];
        mod.startPromote({ project: { id: "p1", type: "classification" }, images,
          onDone: (ids) => done.push(ids) });
        press(".dialog-foot .btn-primary");
        await settle();
        return [dialogOf() !== null, dialogOf().querySelector(".field-error").textContent, done.length];
        """
    )
    assert dom_run(MODULE, code) == [True, "no way", 0]
