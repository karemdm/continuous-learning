import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("pages", "evaluate.js")
CURRENT = json.dumps(STATIC_DIR.joinpath("js", "shell", "current-project.js").as_uri())

SETUP = (
    "const CURRENT = "
    + CURRENT
    + """;
process.on("unhandledRejection", () => {});
globalThis.CSS = { escape: (text) => String(text) };
const { setCurrentProject } = await import(CURRENT);
Object.defineProperty(Element.prototype, "options", {
  get() { return this.children.filter((child) => child.localName === "option"); },
});
const calls = [];
const answers = {};
globalThis.fetch = async (path) => {
  calls.push(path);
  const answer = answers[path] ?? { status: 200, body: {} };
  return { ok: answer.status < 400, status: answer.status, headers: { get: () => null },
    json: async () => answer.body };
};
window.location = { hash: "#/p/p1/evaluate" };
const BASE = "/api/projects/p1/types/classification";
const reply = (path, body, status = 200) => {
  document.dispatchEvent(new CustomEvent("cl:queue"));  // the API forgets the summary it kept
  answers[path] = { status, body };
};
const FAMILY = { id: "memory", functionality: "classification", approach: "memory", label: "Memory",
  variants: [{ id: "s", label: "Small" }], operations: {} };
const card = (number, status = "none") => ({ number, family: "memory", variant: "s", measure: { status } });
const serve = ({ models = [], suggesting = null, total = 0, labeled = 0 } = {}) => {
  reply("/api/projects/p1", { id: "p1", name: "Demo" });
  reply("/api/projects/p1/types", { types: [{ id: "classification", classes: [{ id: "c1", name: "cat",
    color: "#f00" }] }] });
  reply("/api/families", { families: [FAMILY] });
  reply(BASE + "/models", { models, suggesting });
  reply(BASE + "/models/current", { current: null });
  reply(BASE + "/labels/summary", { per_class: {}, reference: { total, per_class: { c1: total } }, labeled });
};
const make = () => {
  const root = document.createElement("div");
  for (const name of ["evaluate-body", "evaluate-error-text", "evaluate-error",
    "evaluate-loading"]) {
    const node = document.createElement("div");
    node.setAttribute("id", name);
    root.append(node);
  }
  root.querySelector("#evaluate-error").hidden = true;
  setCurrentProject({ id: "p1", name: "Demo" });
  document.body.append(root);
  return root;
};
const settle = async () => { for (let i = 0; i < 16; i += 1) await tick(); };
const body = (root) => root.querySelector("#evaluate-body");
const links = (root) => body(root).querySelectorAll("a").map((a) => [a.className, a.getAttribute("href")]);
"""
)


def run(script: str) -> object:
    return dom_run(MODULE, SETUP + script)


@needs_node
def test_evaluate_without_reference_images_is_one_empty_state_that_opens_the_import_in_data():
    found = run("""
    serve({ models: [card(1)], total: 0, labeled: 0 });
    const plain = make();
    mod.showEvaluate(plain, () => {});
    await settle();
    serve({ models: [card(1)], total: 0, labeled: 5 });
    const labeled = make();
    mod.showEvaluate(labeled, () => {});
    await settle();
    return [body(plain).querySelectorAll("section").length, links(plain).map((l) => l[0]),
      links(plain)[0][1], links(labeled).map((l) => l[0]), calls.filter((path) => path.includes("/measure"))];
    """)
    plain_sections, plain_classes, import_link, labeled_classes, _ = found
    assert plain_sections == 1 and import_link == "#/p/p1/data?import=labeled"
    assert plain_classes[0] == "btn btn-primary"  # the import is the one main button
    # a project with labeled images offers to keep some of them first, as the main button
    assert labeled_classes[:2] == ["btn btn-primary reserve-link", "btn btn-secondary"]


@needs_node
def test_the_empty_state_without_reference_images_puts_its_buttons_on_one_row_primary_first():
    found = run("""
    serve({ models: [card(1)], total: 0, labeled: 5 });
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    const row = body(root).querySelector(".empty-actions");
    const section = body(root).querySelector("section");
    const outside = section.children.filter((node) => node.localName === "a").map((a) => a.className);
    const texts = section.children.filter((node) => node.localName === "p").map((p) => p.textContent);
    return [row.children.map((node) => node.className), outside, texts];
    """)
    assert found[:2] == [["btn btn-primary reserve-link", "btn btn-secondary"], ["btn btn-link"]]
    assert found[2] == ["ui.evaluate.empty.text ui.evaluate.empty.ways"]  # why and the two ways, said once


@needs_node
def test_evaluate_without_a_version_says_so_and_links_to_models_before_it_asks_for_reference_images():
    found = run("""
    serve({ models: [], total: 0 });
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    return [body(root).querySelector("h2").textContent, links(root)];
    """)
    assert found == [
        "ui.evaluate.none.title",
        [["btn btn-primary", "#/p/p1/models"]],
    ]
    for language in ("pt", "en"):
        words = texts(language)
        assert all(words[f"ui.evaluate.none.{key}"] for key in ("title", "text", "go"))


@needs_node
def test_evaluate_checks_the_families_before_it_calls_the_models_route_of_a_type():
    found = run("""
    serve({ models: [card(1)] });
    reply("/api/families", { families: [] });
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    return [body(root).querySelector(".type-soon-state") !== null,
      calls.filter((path) => path.includes("/models")),
      root.querySelector("#evaluate-error").hidden, root.querySelector("#evaluate-loading").hidden];
    """)
    assert found == [True, [], True, True]


@needs_node
def test_the_next_step_takes_the_version_the_suggestions_come_from_as_in_use():
    found = run("""
    serve({ models: [card(1), card(2)], suggesting: 2, total: 8 });
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    const picked = root.querySelector("#evaluate-model");
    return [picked.value, picked.options.map((option) => option.textContent.startsWith("m")),
      root.querySelector(".evaluate-next-host").textContent.includes("ui.evaluate.next.learn_again")];
    """)
    # the version in use is the one shown first; it was measured on none of the 8 images kept now
    assert found == ["2", [True, True], True]


@needs_node
def test_a_version_that_learned_from_every_image_kept_to_measure_is_not_said_measured_on_none():
    found = run("""
    const left = { ...card(1), measure: { status: "none", n: 0, similar_to_example: 3 } };
    serve({ models: [left], suggesting: 1, total: 8 });
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    const next = root.querySelector(".evaluate-next-host").textContent;
    const text = root.textContent;
    return [text.includes("ui.evaluate.model_left_out"), text.includes("ui.evaluate.model_on"),
      next.includes("ui.evaluate.next.reserve_other")];
    """)
    assert found == [True, False, True]


@needs_node
def test_a_version_with_too_few_images_kept_is_not_said_measured_on_them():
    found = run("""
    const short = { ...card(1), measure: { status: "not_enough_data", n: 8, floor: 10, classes: [] } };
    serve({ models: [short], suggesting: 1, total: 10 });
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    const text = root.textContent;
    return [text.includes("ui.evaluate.model_not_enough"), text.includes("ui.evaluate.model_on")];
    """)
    assert found == [True, False]


@needs_node
def test_a_version_short_only_by_near_duplicates_asks_to_keep_more_images_and_not_to_learn_again():
    found = run("""
    const short = { ...card(1), measure: { status: "not_enough_data", n: 8, similar_to_example: 2, floor: 10,
      classes: [{ class: "c1", n: 8 }] } };
    serve({ models: [short], suggesting: 1, total: 10 });
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    const next = root.querySelector(".evaluate-next-host").textContent;
    return [next.includes("ui.evaluate.next.learn_again"), next.includes("ui.evaluate.next.reserve_near")];
    """)
    assert found == [False, True]
    for language in ("pt", "en"):
        assert "{classes}" in texts(language)["ui.evaluate.next.reserve_near"]


HELD = """
    const held = { ...card(1), measure: { status: "not_enough_data", n: 8, floor: 10,
      classes: [{ class: "c1", n: 0, enough: false }, { class: "c2", n: 30, enough: true }] } };
    serve({ models: [held], suggesting: 1, total: 8 });
    TYPE_SETUP
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    return root.querySelector(".evaluate-next-host").textContent;
"""
DETECTION = """
    const D = "/api/projects/p1/types/detection";
    reply("/api/projects/p1/types", { types: [{ id: "detection", classes: [{ id: "c1", name: "cat",
      color: "#f00" }] }] });
    reply("/api/families", { families: [{ ...FAMILY, functionality: "detection" }] });
    for (const path of ["/models", "/models/current", "/labels/summary"]) {
      answers[D + path] = answers[BASE + path];
    }
"""


@needs_node
def test_a_headline_withheld_for_a_class_without_boxes_names_that_class_and_not_a_missing_number():
    found = run(HELD.replace("TYPE_SETUP", DETECTION))
    assert "ui.evaluate.next.reserve_boxes" in found
    for language in ("pt", "en"):
        assert "{classes}" in texts(language)["ui.evaluate.next.reserve_boxes"]
        assert "{missing}" in texts(language)["ui.evaluate.next.reserve_boxes"]
        assert "{missing}" in texts(language)["ui.evaluate.next.reserve_missing"]


@needs_node
def test_a_class_short_of_images_to_measure_in_a_classification_project_does_not_speak_of_boxes():
    found = run(HELD.replace("TYPE_SETUP", ""))
    assert "ui.evaluate.next.reserve_boxes" not in found
    assert "ui.evaluate.next.reserve_missing" in found


@needs_node
def test_a_failure_to_read_the_models_is_shown_in_the_page_in_place_of_the_loading_shape():
    found = run("""
    serve({ models: [card(1)] });
    reply(BASE + "/models", { code: "unknown", detail: "It broke" }, 500);
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    return [root.querySelector("#evaluate-error").hidden,
      root.querySelector("#evaluate-error-text").textContent,
      root.querySelector("#evaluate-loading").hidden];
    """)
    assert found == [False, "It broke", True]


@needs_node
def test_a_models_route_that_says_the_type_is_not_available_shows_the_calm_notice_and_no_error():
    found = run("""
    serve({ models: [card(1)] });
    reply(BASE + "/models", { code: "type_not_available" }, 404);
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    return [body(root).querySelector(".type-soon-state") !== null,
      root.querySelector("#evaluate-error").hidden, root.querySelector("#evaluate-loading").hidden];
    """)
    assert found == [True, True, True]


@needs_node
def test_the_likely_card_is_on_evaluate_with_a_measured_reference_set_of_a_classification_type():
    found = run("""
    serve({ models: [card(1)], suggesting: 1, total: 8 });
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    return [body(root).querySelectorAll(".evaluate-likely").length,
      body(root).querySelectorAll("section").length > 3];
    """)
    assert found == [1, True]


@needs_node
def test_the_images_kept_to_measure_do_not_count_as_left_to_label_in_the_next_step():
    found = run("""
    const measured = { ...card(1), measure: { status: "measured", n: 8, accuracy: 0.9 } };
    const steps = [];
    for (const images of [10, 12]) {
      serve({ models: [measured], suggesting: 1, total: 8, labeled: 2 });
      // the summary counts the 8 images kept to measure among the unlabeled ones
      const summary = answers[BASE + "/labels/summary"].body;
      Object.assign(summary, { total_images: images, unlabeled: images - 2 });
      const root = make();
      mod.showEvaluate(root, () => {});
      await settle();
      const next = root.querySelector(".evaluate-next-host").textContent;
      steps.push([next.includes("ui.evaluate.next.use_kept"), next.includes("ui.evaluate.next.label")]);
      root.remove();
    }
    return steps;
    """)
    # every image labeled or kept: use the kept ones as examples; two left to label: label them
    assert found == [[True, False], [False, True]]


@needs_node
def test_a_clearly_better_version_is_said_once_in_place_of_the_advice_to_compare():
    found = run("""
    const measured = (number, value, low, high) => ({ ...card(number), measure: { status: "measured",
      primary: "macro_f1", n: 36, macro_f1: { value, low, high } } });
    serve({ models: [measured(10, 0.52, 0.37, 0.66), measured(9, 1, 0.9, 1)], suggesting: 10, total: 36,
      labeled: 18 });
    const root = make();
    mod.showEvaluate(root, () => {});
    await settle();
    const next = root.querySelector(".evaluate-next-host").textContent;
    const keys = ["ui.evaluate.better", "ui.models.better", "ui.evaluate.next.compare",
      "ui.evaluate.next.open_versions"];
    return keys.map((key) => next.includes(key));
    """)
    assert found == [True, False, False, True]


@needs_node
def test_a_measure_on_frames_of_a_video_cut_into_segments_says_it_can_be_optimistic():
    found = run("""
    const measured = { ...card(1), measure: { status: "measured", n: 8, accuracy: 0.9 } };
    const said = [];
    for (const same of [0, 8]) {
      serve({ models: [measured], suggesting: 1, total: 8, labeled: 2 });
      answers[BASE + "/labels/summary"].body.reference.same_video = same;
      const root = make();
      mod.showEvaluate(root, () => {});
      await settle();
      said.push(root.querySelector(".evaluate-next-host").textContent.includes("ui.evaluate.verdict.same_video"));
      root.remove();
    }
    return said;
    """)
    assert found == [False, True]
