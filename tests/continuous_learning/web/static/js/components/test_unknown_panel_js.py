from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "unknown-panel.js")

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
const BASE = "/api/projects/p1/types/classification";
const cluster = (id, images) => ({ id, size: images.length, images, sample: images.slice(0, 2) });
const report = (over = {}) => ({
  model: 2, unknown: 5, ignored: 0, ignored_ids: [], batches: [],
  clusters: [cluster("k1", ["a", "b", "c"])], ...over,
});
const serve = (data) => { routes[`GET ${BASE}/unknown`] = data; };
const build = async (over = {}) => {
  const project = { id: "p1", type: "classification", classes: [] };
  const labeled = [];
  const panel = mod.createUnknownPanel({ project, onLabeled: () => labeled.push(1), ...over });
  await settle();
  document.body.append(panel.element);
  return { panel, project, labeled };
};
const buttons = (panel) => panel.element.querySelectorAll("li button");
"""


@needs_node
def test_the_panel_stays_hidden_without_a_model_or_when_nothing_is_unknown_or_ignored():
    code = (
        SETUP
        + """
        const seen = [];
        for (const over of [{ model: null }, { unknown: 0, ignored: 0, clusters: [] }]) {
          serve(report(over));
          seen.push((await build()).panel.element.hidden);
        }
        routes[`GET ${BASE}/unknown`] = { status: 500, data: { code: "boom" } };
        seen.push((await build()).panel.element.hidden);
        return seen;
        """
    )
    assert dom_run(MODULE, code) == [True, True, True]


@needs_node
def test_each_group_is_a_card_with_its_thumbnails_and_the_three_choices():
    code = (
        SETUP
        + """
        serve(report({ clusters: [cluster("k1", ["a", "b", "c"]), cluster("k2", ["d"])] }));
        const { panel } = await build();
        const cards = panel.element.querySelectorAll(".unknown-card");
        return {
          hidden: panel.element.hidden,
          ids: cards.map((card) => card.getAttribute("data-cluster")),
          thumbs: cards[0].querySelectorAll("img").map((img) => img.getAttribute("src")),
          choices: cards[0].querySelectorAll("button").length,
        };
        """
    )
    result = dom_run(MODULE, code)
    assert result["hidden"] is False and result["ids"] == ["k1", "k2"] and result["choices"] == 3
    assert result["thumbs"] == ["/api/images/a/thumb", "/api/images/b/thumb"]


@needs_node
def test_a_batch_that_looks_different_is_called_out_with_one_line_per_such_batch():
    code = (
        SETUP
        + """
        const batch = (name, different) => ({ batch: name, different, unknown: 9, images: 20, share: 0.45,
          others: 0.1 });
        serve(report({ unknown: 0, clusters: [], batches: [batch("day1", true), batch("day2", false)] }));
        const { panel } = await build();
        return [panel.element.hidden, panel.element.querySelectorAll(".unknown-batches li").length,
                panel.element.querySelectorAll(".unknown-alert").length];
        """
    )
    assert dom_run(MODULE, code) == [False, 1, 1]


@needs_node
def test_ignoring_a_group_posts_its_images_and_reads_the_report_again():
    code = (
        SETUP
        + """
        serve(report());
        routes[`POST ${BASE}/unknown/ignore`] = {};
        const { panel } = await build();
        serve(report({ clusters: [], unknown: 2, ignored: 3, ignored_ids: ["a", "b", "c"] }));
        buttons(panel)[2].click();
        await settle();
        const post = calls.find((call) => call.method === "POST");
        return [post.body, panel.element.querySelectorAll(".unknown-card").length,
          toastTexts()[0].includes("ui.unknown.ignored")];
        """
    )
    assert dom_run(MODULE, code) == [{"image_ids": ["a", "b", "c"], "undo": False}, 0, True]


@needs_node
def test_ignored_images_can_be_shown_again_with_undo_set():
    code = (
        SETUP
        + """
        serve(report({ ignored: 2, ignored_ids: ["x", "y"] }));
        routes[`POST ${BASE}/unknown/ignore`] = {};
        const { panel } = await build();
        panel.element.querySelector("p.muted .btn-link").click();
        await settle();
        return [calls.find((call) => call.method === "POST").body,
          toastTexts()[0].includes("ui.unknown.shown_again")];
        """
    )
    assert dom_run(MODULE, code) == [{"image_ids": ["x", "y"], "undo": True}, True]


@needs_node
def test_create_class_refuses_an_empty_name_then_makes_the_class_and_labels_the_group_with_it():
    code = (
        SETUP
        + """
        serve(report());
        routes[`POST ${BASE}/classes`] = { id: "c9", name: "bird" };
        routes[`POST ${BASE}/labels/bulk`] = { updated: ["a", "b", "c"] };
        const { panel, project, labeled } = await build();
        buttons(panel)[0].click();
        press(".dialog-foot .btn-primary");
        await settle();
        const refused = [dialogOf() !== null, dialogOf().querySelector(".field-error").textContent,
          calls.length];
        dialogOf().querySelector("#unknown-class-name").value = " bird ";
        press(".dialog-foot .btn-primary");
        await settle();
        const posts = calls.filter((call) => call.method === "POST");
        return { refused, bodies: posts.map((call) => call.body), classes: project.classes.map((c) => c.id),
                 labeled: labeled.length, open: dialogOf() !== null,
                   recent: localStorage.getItem("cl.recent_p1") };
        """
    )
    result = dom_run(MODULE, code)
    assert result["refused"] == [True, "ui.unknown.create.empty", 1]
    assert result["bodies"] == [{"name": "bird"}, {"image_ids": ["a", "b", "c"], "class_id": "c9"}]
    assert result["classes"] == ["c9"] and result["labeled"] == 1 and result["open"] is False
    assert result["recent"] == '["c9"]'


@needs_node
def test_a_refused_new_class_is_written_in_the_dialog_which_stays_open():
    code = (
        SETUP
        + """
        serve(report());
        routes[`POST ${BASE}/classes`] = { status: 409, data: { code: "name_taken", detail: "taken" } };
        const { panel, labeled } = await build();
        buttons(panel)[0].click();
        dialogOf().querySelector("#unknown-class-name").value = "bird";
        press(".dialog-foot .btn-primary");
        await settle();
        return [dialogOf() !== null, dialogOf().querySelector(".field-error").hidden, labeled.length];
        """
    )
    assert dom_run(MODULE, code) == [True, False, 0]
