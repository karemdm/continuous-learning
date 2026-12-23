# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("components", "project-dialogs.js")

DIALOGS = """
const setAttribute = Element.prototype.setAttribute;
Element.prototype.setAttribute = function (name, value) {
  setAttribute.call(this, name, value);
  if (name === "value") this.value = String(value);  // a field built with a value shows it, as in a browser
};
globalThis.HTMLInputElement = Element;
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const requests = [];
const answers = {
  "/api/types": { types: [{ id: "classification" }, { id: "detection" }, { id: "anomaly" }] },
  "/api/templates": { templates: [] },
  "/api/projects": { projects: [] },
  "/api/projects/p1/impact": { images: 12, labels: 3, references: 0, suggestions: 0, busy: null },
};
globalThis.fetch = async (url, init = {}) => {
  const method = init.method ?? "GET";
  requests.push([method, String(url), init.body ? JSON.parse(init.body) : null]);
  const data = method === "GET" ? answers[String(url)] : { id: "p2", name: "New" };
  return { ok: true, status: init.method === "DELETE" ? 204 : 200, json: async () => data, headers: new Headers() };
};
const created = [];
const type = (input, text) => {
  input.value = text;
  input.dispatchEvent(new Event("input"));
};
const enter = (target) => target.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: "Enter" }));
const openNew = async () => {
  await mod.newProjectDialog((project) => created.push(project.id));
  const dialog = document.querySelector("dialog");
  return { dialog, name: dialog.querySelector("#np-name"), create: dialog.querySelector(".dialog-foot .btn-primary"),
    boxes: [...dialog.querySelectorAll('input[name="np-type"]')], general: dialog.querySelectorAll('[role="alert"]').at(-1) };
};
"""


@needs_node
def test_the_new_project_dialog_offers_every_type_unticked():
    shown = dom_run(
        MODULE,
        DIALOGS
        + """
        const { dialog, boxes } = await openNew();
        return { boxes: boxes.map((box) => [box.value, box.disabled, box.checked]),
          create: dialog.querySelector(".dialog-foot .btn-primary").disabled };
        """,
    )
    assert shown["boxes"] == [
        ["classification", False, False],
        ["detection", False, False],
        ["anomaly", False, False],
    ]
    assert shown["create"] is True  # no name yet


@needs_node
def test_the_new_project_dialog_opens_at_once_with_the_name_focused_and_refuses_a_taken_name():
    shown = dom_run(
        MODULE,
        DIALOGS
        + """
        answers["/api/projects"] = { projects: [{ id: "p1", name: "Cats", updated: "2026-01-01" }] };
        const pending = mod.newProjectDialog(() => undefined);
        const early = [document.querySelector("dialog") !== null, document.activeElement?.id, document.querySelector("#np-source") === null];
        await pending;
        const { name, create } = { name: document.querySelector("#np-name"), create: document.querySelector(".dialog-foot .btn-primary") };
        type(name, "  cats ");
        const select = document.querySelector("#np-source");
        select.value = "project:p1";
        select.dispatchEvent(new Event("change"));
        return { early, error: document.querySelector("#np-name-error").textContent, off: create.disabled };
        """,
    )
    assert shown["early"] == [True, "np-name", True]
    assert shown["error"] != "" and shown["off"] is True


@needs_node
def test_the_new_project_dialog_ticks_no_type_and_enter_without_one_goes_to_the_types():
    # Enter in the name created a classification project without the type ever being chosen
    shown = dom_run(
        MODULE,
        DIALOGS
        + """
        const { name, boxes, general } = await openNew();
        type(name, "Cats");
        enter(name);
        await tick();
        const refused = [general.textContent, document.activeElement === boxes[0], requests.filter(([method]) => method === "POST").length];
        boxes[1].checked = true;
        boxes[1].dispatchEvent(new Event("change", { bubbles: true }));
        const cleared = general.textContent;
        enter(name);
        await tick();
        await tick();
        return { refused, cleared, sent: requests.filter(([method]) => method === "POST"), created };
        """,
    )
    assert shown["refused"][1:] == [True, 0] and shown["refused"][0] != ""
    assert shown["cleared"] == ""
    assert shown["sent"] == [
        ["POST", "/api/projects", {"name": "Cats", "description": "", "types": ["detection"]}]
    ]
    assert shown["created"] == ["p2"]


@needs_node
def test_the_new_project_dialog_offers_several_classes_per_image_with_classification_only():
    shown = dom_run(
        MODULE,
        DIALOGS
        + """
        const { dialog, name, boxes } = await openNew();
        const block = dialog.querySelector(".np-multi-label");
        const hidden = [block.hidden];
        boxes[0].checked = true;
        boxes[0].dispatchEvent(new Event("change", { bubbles: true }));
        hidden.push(block.hidden);
        dialog.querySelector("#np-multi-label").checked = true;
        type(name, "Scenes");
        enter(name);
        await tick();
        await tick();
        return { hidden, sent: requests.filter(([method]) => method === "POST") };
        """,
    )
    assert shown["hidden"] == [True, False]
    assert shown["sent"] == [
        [
            "POST",
            "/api/projects",
            {"name": "Scenes", "description": "", "types": ["classification"], "multi_label": True},
        ]
    ]


@needs_node
def test_deleting_a_project_asks_for_the_name_only_to_delete_it_for_good():
    shown = dom_run(
        MODULE,
        DIALOGS
        + """
        const deleted = [];
        await mod.deleteProjectDialog({ id: "p1", name: "Cats" }, (project) => deleted.push(project.id));
        const dialog = document.querySelector("dialog");
        const button = dialog.querySelector(".btn-danger");
        const input = dialog.querySelector("#delete-project-name");
        const purge = dialog.querySelector("#delete-project-purge");
        const out = { impact: [...dialog.querySelectorAll("[data-impact]")].map((li) => li.dataset.impact), first: [button.disabled, input.closest("[hidden]") !== null],
          label: dialog.querySelector('label[for="delete-project-name"]').textContent };
        purge.checked = true;
        purge.dispatchEvent(new Event("change"));
        out.asked = [button.disabled, input.closest("[hidden]") !== null];
        type(input, "Dogs");
        out.wrong = button.disabled;
        type(input, " Cats ");
        out.right = button.disabled;
        purge.checked = false;
        purge.dispatchEvent(new Event("change"));
        enter(input);
        await tick();
        await tick();
        out.sent = requests.at(-1);
        out.deleted = deleted;
        return out;
        """,
    )
    assert shown["impact"] == ["images", "labels"]
    assert shown["first"][0] is False and shown["first"][1] is True
    assert shown["asked"] == [True, False] and shown["wrong"] is True and shown["right"] is False
    assert shown["label"] == "ui.project.delete_type"
    assert shown["sent"] == ["DELETE", "/api/projects/p1", None] and shown["deleted"] == ["p1"]


@needs_node
def test_the_toast_after_a_delete_offers_undo_that_restores_the_project_from_the_trash():
    shown = dom_run(
        MODULE,
        DIALOGS
        + """
        answers["/api/trash"] = { projects: [{ id: "c9", project_id: "p1", name: "Cats" }, { id: "c1", project_id: "p1", name: "Cats" }] };
        const order = [];
        const restored = [];
        await mod.deleteProjectDialog({ id: "p1", name: "Cats" }, async () => { order.push("page"); }, (project) => restored.push(project.id));
        document.querySelector("dialog .btn-danger").click();
        for (let i = 0; i < 8; i += 1) await tick();
        const buttons = toasts.querySelectorAll("button").map((button) => button.textContent);
        toasts.querySelectorAll("button").find((button) => button.textContent === "ui.project.deleted_undo").click();
        for (let i = 0; i < 8; i += 1) await tick();
        return { order, buttons, calls: requests.slice(-2), restored };
        """,
    )
    assert shown["order"] == ["page"] and "ui.project.deleted_undo" in shown["buttons"]
    assert shown["calls"] == [
        ["GET", "/api/trash", None],
        ["POST", "/api/trash/c9/restore", {}],
    ]  # the last deleted copy
    assert shown["restored"] == ["p2"]


@needs_node
def test_the_forms_disable_the_button_while_a_field_is_wrong():
    shown = dom_run(
        MODULE,
        DIALOGS
        + """
        const { dialog, name, create } = await openNew();
        const out = [create.disabled];
        type(name, "Cats");
        out.push(create.disabled);
        type(dialog.querySelector("#np-description"), "x".repeat(5000));
        out.push(create.disabled, dialog.querySelector("#np-description").getAttribute("aria-invalid"));
        type(name, "   ");
        out.push(create.disabled, name.getAttribute("aria-invalid"));
        return out;
        """,
    )
    assert shown == [True, False, True, "true", True, "true"]


@needs_node
def test_a_name_the_server_refuses_for_its_characters_is_written_under_the_name():
    shown = dom_run(
        MODULE,
        DIALOGS
        + """
        const answer = globalThis.fetch;
        globalThis.fetch = async (url, init = {}) =>
          init.method === "POST"
            ? { ok: false, status: 422, json: async () => ({ code: "name_invalid", params: { found: "U+200B" } }), headers: new Headers() }
            : answer(url, init);
        const { dialog, name, create, boxes, general } = await openNew();
        type(name, "a\u200bb");
        boxes[0].checked = true;
        create.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        return { under: dialog.querySelector("#np-name-error").textContent, line: general.textContent, focus: document.activeElement?.id };
        """,
    )
    assert shown["under"] != "" and shown["focus"] == "np-name"
    assert shown["line"] == ""  # the line below the types stays empty


def test_the_export_and_train_panels_check_the_path_and_the_consent_before_starting():
    export = read_static("js", "components", "export-dialog.js")
    assert (
        "isBlankPath(s.folder.value)" in export and "disabled = blank" not in export
    )  # the Start button stays enabled
    train = read_static("js", "components", "train-panel.js")
    assert "!agreed && weights && !weights.cached" in train
    assert "askConsent(weights, learnWords(picker.family()).consent, weights.label || variantLabel(" in train
