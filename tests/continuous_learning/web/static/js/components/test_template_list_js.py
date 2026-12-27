from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "template-list.js")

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
const template = (id, name, classes = 2) => ({
  id, name, types: ["classification", "detection"],
  classes: Array.from({ length: classes }, (_, i) => ({ name: `c${i}`, color: "#aa0000",
    type: "classification" })),
});
const card = document.createElement("div");
const holder = document.createElement("div");
holder.setAttribute("data-templates-body", "");
card.append(holder);
document.body.append(card);
const rows = () => holder.querySelectorAll("li");
"""


@needs_node
def test_with_no_template_saved_the_card_says_the_list_is_empty():
    code = (
        SETUP
        + """
        routes["GET /api/templates"] = { templates: [] };
        await mod.showTemplates(card);
        return [rows().length, holder.textContent, holder.firstElementChild.className];
        """
    )
    # the empty line of every app settings card: not a second muted paragraph glued to the help
    assert dom_run(MODULE, code) == [0, "ui.settings.templates_empty", "storage-empty"]


@needs_node
def test_each_template_row_shows_its_name_types_class_count_and_at_most_six_swatches():
    code = (
        SETUP
        + """
        routes["GET /api/templates"] = { templates: [template("t1", "Fruit", 9), template("t2", "Cars", 2)] };
        await mod.showTemplates(card);
        const first = rows()[0];
        return {
          ids: rows().map((row) => row.getAttribute("data-template")),
          name: first.querySelector(".storage-name").textContent,
          detail: first.querySelector(".storage-detail").textContent,
          swatches: [first, rows()[1]].map((row) => row.querySelectorAll(".class-swatch").length),
        };
        """
    )
    result = dom_run(MODULE, code)
    assert result["ids"] == ["t1", "t2"] and result["name"] == "Fruit" and result["swatches"] == [6, 2]
    assert "ui.type.classification.chip, ui.type.detection.chip" in result["detail"]


@needs_node
def test_deleting_asks_first_then_removes_the_template_and_reads_the_list_again():
    code = (
        SETUP
        + """
        let gone = false;
        routes["GET /api/templates"] = () => ({ templates: gone ? [] : [template("t1", "Fruit")] });
        routes["DELETE /api/templates/t1"] = () => { gone = true; return null; };
        await mod.showTemplates(card);
        holder.querySelector("[data-template-delete]").click();
        const asked = [calls.filter((call) => call.method === "DELETE").length,
          dialogOf().querySelector(".dialog-title").textContent];
        press(".dialog-foot .btn-danger");
        await settle();
        return { asked, rows: rows().length, toast: toastTexts()[0], open: dialogOf() !== null };
        """
    )
    result = dom_run(MODULE, code)
    assert result["asked"] == [0, "ui.settings.template.delete_title"] and result["rows"] == 0
    assert "ui.settings.template.deleted" in result["toast"] and result["open"] is False


@needs_node
def test_a_refused_delete_is_written_in_the_dialog_and_the_row_stays():
    code = (
        SETUP
        + """
        routes["GET /api/templates"] = { templates: [template("t1", "Fruit")] };
        routes["DELETE /api/templates/t1"] = { status: 409, data: { code: "busy", detail: "in use" } };
        await mod.showTemplates(card);
        holder.querySelector("[data-template-delete]").click();
        press(".dialog-foot .btn-danger");
        await settle();
        return [dialogOf() !== null, dialogOf().querySelector(".field-error").textContent, rows().length];
        """
    )
    assert dom_run(MODULE, code) == [True, "in use", 1]


@needs_node
def test_the_card_is_drawn_again_when_the_language_changes_until_its_page_is_left():
    code = (
        SETUP
        + """
        routes["GET /api/templates"] = { templates: [template("t1", "Fruit")] };
        const leave = new AbortController();
        await mod.showTemplates(card, leave.signal);
        routes["GET /api/templates"] = { templates: [template("t1", "Fruit"), template("t2", "Cars")] };
        document.dispatchEvent(new CustomEvent("cl:language"));
        await settle();
        const redrawn = rows().length;
        leave.abort();
        document.dispatchEvent(new CustomEvent("cl:language"));
        await settle();
        return [redrawn, calls.length];
        """
    )
    redrawn, reads = dom_run(MODULE, code)
    assert redrawn == 2 and reads == 2


@needs_node
def test_the_templates_follow_the_language_only_while_their_page_is_open():
    shown = dom_run(
        ("components", "template-list.js"),
        """
        const heard = [];
        const hear = document.addEventListener.bind(document);
        document.addEventListener = (type, fn, options) => {
          heard.push([type, Boolean(options?.signal)]);
          hear(type, fn, options);
        };
        const json = async () => ({ templates: [] });
        const answer = { ok: true, status: 200, headers: new Headers(), json };
        globalThis.fetch = async () => answer;
        const card = document.createElement("div");
        const body = document.createElement("div");
        body.setAttribute("data-templates-body", "");
        card.append(body);
        document.body.append(card);
        await mod.showTemplates(card, new AbortController().signal);

        return heard.filter(([type]) => type === "cl:language");
        """,
    )
    assert shown == [["cl:language", True]]
