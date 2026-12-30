# ruff: noqa: E501 (lines of JavaScript)
import pytest
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static
from tests.continuous_learning.web.project_dialogs_stub import PROJECT_DIALOGS_STUB

MODULE = ("components", "project-dialogs.js")


@needs_node
def test_the_new_project_dialog_offers_every_type_unticked():
    shown = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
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
def test_every_type_box_of_the_new_project_dialog_is_named_by_its_title():
    named = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
        + """
        const { dialog, boxes } = await openNew();
        return boxes.map((box) => dialog.querySelector(`#${box.getAttribute("aria-labelledby")}`) !== null);
        """,
    )
    assert named == [True, True, True]


@needs_node
def test_the_new_project_dialog_opens_at_once_with_the_name_focused_and_refuses_a_taken_name():
    shown = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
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
        PROJECT_DIALOGS_STUB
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
        PROJECT_DIALOGS_STUB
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
def test_the_forms_disable_the_button_while_a_field_is_wrong():
    shown = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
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
def test_a_disabled_create_button_says_the_name_is_missing_until_one_is_typed():
    shown = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
        + """
        const { dialog, name } = await openNew();
        const hint = () => dialog.querySelector("#np-create-hint").textContent;
        const out = [hint()];
        type(name, "Cats");
        out.push(hint());
        return out;
        """,
    )
    assert shown == ["ui.project.create_needs_name", ""]


@needs_node
@pytest.mark.parametrize(
    ("code", "field"),
    [("name_invalid", "np-name"), ("name_too_long", "np-name"), ("text_too_long", "np-description")],
)
def test_a_refusal_of_the_server_is_written_under_the_field_it_is_about(code, field):
    shown = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
        + """
        const answer = globalThis.fetch;
        globalThis.fetch = async (url, init = {}) =>
          init.method === "POST"
            ? { ok: false, status: 422, json: async () => ({ code: "CODE", params: { found: "U+200B", length: 81, max: 80 } }), headers: new Headers() }
            : answer(url, init);
        const { dialog, name, create, boxes, general } = await openNew();
        type(name, "a\u200bb");
        boxes[0].checked = true;
        create.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        return { under: dialog.querySelector("#FIELD-error").textContent, line: general.textContent, focus: document.activeElement?.id };
        """.replace("CODE", code).replace("FIELD", field),
    )
    assert shown["under"] != "" and shown["focus"] == field
    assert shown["line"] == ""  # the line below the types stays empty


def test_the_export_and_train_panels_check_the_path_and_the_consent_before_starting():
    export = read_static("js", "components", "export-dialog.js")
    assert (
        "isBlankPath(s.folder.value)" in export and "disabled = blank" not in export
    )  # the Start button stays enabled
    train = read_static("js", "components", "train-panel.js")
    assert "!agreed && weights && !weights.cached" in train
    assert "askConsent(weights, learnWords(picker.family()).consent, weights.label || variantLabel(" in train


@needs_node
def test_editing_a_project_deleted_in_another_tab_closes_the_dialog_and_says_so():
    shown = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
        + """
        globalThis.fetch = async () => ({ ok: false, status: 404, json: async () => ({ code: "project_not_found", params: {} }), headers: new Headers() });
        const calls = [];
        mod.editProjectDialog({ id: "p1", name: "Cats", description: "" }, "name", () => calls.push("saved"), () => calls.push("gone"));
        document.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        await tick();
        await new Promise((resolve) => setTimeout(resolve, 0));
        return { open: document.querySelector("dialog")?.open ?? false, toast: toasts.textContent, calls };
        """,
    )
    assert shown["open"] is False and shown["calls"] == ["gone"]
    assert "project_not_found" in shown["toast"]
