from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "template-start.js")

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
const template = { id: "t1", name: "Fruit", types: ["classification"], classes: [{ name: "apple",
  color: "#f00", type: "classification" }], description: "kit" };
const sources = (templates, projects) => {
  routes["GET /api/templates"] = { templates };
  routes["GET /api/projects"] = { projects };
};
const choose = (field, value) => {
  const select = field.row.querySelector("select");
  select.value = value;
  select.dispatchEvent(new Event("change"));
};
"""


@needs_node
def test_nothing_is_offered_when_there_is_no_template_and_no_project():
    code = SETUP + "sources([], []); return (await mod.startFromField(() => undefined)) === null;"
    assert dom_run(MODULE, code) is True


@needs_node
def test_nothing_is_offered_when_the_server_cannot_be_asked():
    code = (
        SETUP
        + """
        routes["GET /api/templates"] = { status: 500, data: { code: "boom" } };
        routes["GET /api/projects"] = { status: 500, data: { code: "boom" } };
        return (await mod.startFromField(() => undefined)) === null;
        """
    )
    assert dom_run(MODULE, code) is True


@needs_node
def test_the_list_starts_with_an_empty_project_then_groups_templates_and_projects():
    code = (
        SETUP
        + """
        sources([template], [{ id: "p2", name: "Cars" }]);
        const field = await mod.startFromField(() => undefined);
        const select = field.row.querySelector("select");
        return {
          values: select.querySelectorAll("option").map((option) => option.getAttribute("value")),
          groups: select.querySelectorAll("optgroup").map((group) => group.getAttribute("label")),
          body: field.source(),
          hint: field.row.querySelector(".field-hint").textContent,
        };
        """
    )
    result = dom_run(MODULE, code)
    assert result["values"] == ["", "template:t1", "project:p2"] and len(result["groups"]) == 2
    assert result["body"] == {}
    assert result["hint"] == "ui.template.start.hint"  # what is copied: never the images


@needs_node
def test_the_projects_are_listed_newest_first_like_the_projects_page():
    code = (
        SETUP
        + """
        sources([], [
          { id: "p1", name: "Old", updated: "2026-01-01T10:00:00" },
          { id: "p3", name: "New", updated: "2026-03-01T10:00:00" },
          { id: "p2", name: "Mid", updated: "2026-02-01T10:00:00" },
        ]);
        const field = await mod.startFromField(() => undefined);
        const options = field.row.querySelectorAll("option").map((option) => option.getAttribute("value"));
        return [options, field.names];
        """
    )
    assert dom_run(MODULE, code) == [["", "project:p3", "project:p2", "project:p1"], ["New", "Mid", "Old"]]


@needs_node
def test_choosing_a_template_previews_it_tells_the_form_and_sends_the_template_id():
    code = (
        SETUP
        + """
        sources([template], []);
        const told = [];
        const field = await mod.startFromField((chosen) => told.push(chosen));
        choose(field, "template:t1");
        await settle();
        const preview = field.row.querySelector("#np-source-preview");
        const shown = [preview.querySelectorAll(".class-chip-name").map((n) => n.textContent),
          preview.textContent.includes("kit")];
        const body = field.source();
        choose(field, "");
        await settle();
        return [told, shown, body, preview.children.length, field.source()];
        """
    )
    told, shown, body, left, empty = dom_run(MODULE, code)
    assert told == [True, False] and shown == [["apple"], True]
    assert body == {"template": "t1"} and left == 0 and empty == {}


@needs_node
def test_choosing_a_project_previews_its_draft_and_sends_it_as_the_source_of_the_classes():
    code = (
        SETUP
        + """
        sources([], [{ id: "p2", name: "Cars" }]);
        routes["GET /api/projects/p2/template-draft"] = {
          types: ["detection"], classes: [{ name: "car", color: "#00f", type: "detection" }],
          description: "must not show",
        };
        const field = await mod.startFromField(() => undefined);
        choose(field, "project:p2");
        await settle();
        const preview = field.row.querySelector("#np-source-preview");
        return [preview.querySelectorAll(".class-chip-name").map((n) => n.textContent),
                preview.textContent.includes("must not show"), field.source()];
        """
    )
    assert dom_run(MODULE, code) == [["car"], False, {"classes_from": "p2"}]
