from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "template-dialogs.js")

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
const project = { id: "p1", name: "Fruit" };
const draft = { types: ["classification"], classes: [{ name: "apple", color: "#ff0000",
  type: "classification" }] };
const field = (id) => dialogOf().querySelector(`#${id}`);
const type = (id, text) => { field(id).value = text; field(id).dispatchEvent(new Event("input")); };
const confirmButton = () => dialogOf().querySelector(".dialog-foot .btn-primary");
"""


@needs_node
def test_the_dialog_previews_what_is_kept_and_starts_with_the_project_name_and_an_enabled_button():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/template-draft"] = draft;
        await mod.saveTemplateDialog(project, () => undefined);
        return {
          title: dialogOf().querySelector(".dialog-title").textContent,
          preview: dialogOf().querySelectorAll(".class-chip-name").map((node) => node.textContent),
          attribute: field("st-name").value,
          disabled: confirmButton().disabled,
        };
        """
    )
    result = dom_run(MODULE, code)
    assert result["title"] == "ui.template.save.title" and result["preview"] == ["apple"]
    assert result["attribute"] == "Fruit" and result["disabled"] is False


@needs_node
def test_a_failed_draft_read_still_opens_the_dialog_without_a_preview():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/template-draft"] = { status: 500, data: { code: "boom" } };
        await mod.saveTemplateDialog(project);
        return [dialogOf() !== null, dialogOf().querySelectorAll(".template-preview").length];
        """
    )
    assert dom_run(MODULE, code) == [True, 0]


@needs_node
def test_an_empty_name_disables_the_confirm_button_and_shows_its_problem():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/template-draft"] = draft;
        await mod.saveTemplateDialog(project);
        type("st-name", "   ");
        return [confirmButton().disabled, field("st-name-error").textContent !== ""];
        """
    )
    assert dom_run(MODULE, code) == [True, True]


@needs_node
def test_saving_posts_the_project_name_and_description_then_reports_and_hands_over_the_template():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/template-draft"] = draft;
        routes["POST /api/templates"] = { id: "t9", name: "Fruit kit" };
        const saved = [];
        await mod.saveTemplateDialog(project, (template) => saved.push(template.id));
        type("st-name", "Fruit kit");
        type("st-description", "apples");
        confirmButton().click();
        await settle();
        return { body: calls.at(-1).body, saved, toast: toastTexts()[0], open: dialogOf() !== null };
        """
    )
    result = dom_run(MODULE, code)
    assert result["body"] == {"project_id": "p1", "name": "Fruit kit", "description": "apples"}
    assert (
        result["saved"] == ["t9"] and "ui.template.save.done" in result["toast"] and result["open"] is False
    )


@needs_node
def test_a_taken_name_is_written_under_the_name_field_and_keeps_the_dialog_open():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/template-draft"] = draft;
        routes["POST /api/templates"] = { status: 409, data: { code: "name_taken", detail: "already used" } };
        const saved = [];
        await mod.saveTemplateDialog(project, () => saved.push(1));
        confirmButton().click();
        await settle();
        return [dialogOf() !== null, field("st-name-error").textContent,
          field("st-name").getAttribute("aria-invalid"), saved.length];
        """
    )
    assert dom_run(MODULE, code) == [True, "already used", "true", 0]
