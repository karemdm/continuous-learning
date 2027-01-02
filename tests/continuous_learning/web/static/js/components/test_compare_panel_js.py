# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import WIDGET_KEYS, needs_node, read_static

MODULE = ("components", "compare-panel.js")

PANEL = """
Object.defineProperty(Element.prototype, "options", { get() { return this.children.filter((node) => node.localName === "option"); } });
const requests = [];
const side = (model) => ({ model, macro_f1: null, accuracy: null });
let answer = { verdict: "not_enough_data", a: side(2), b: side(1), classes: [], n: 10, groups: 3, floor: 5 };
globalThis.fetch = async (url) => {
  requests.push(String(url));
  return { ok: true, status: 200, json: async () => answer, headers: new Headers() };
};
const card = (number) => ({ number, type: "classification", measure: { status: "ok", n: { images: 10 } } });
const ctx = { project: { id: "p1", type: "classification", classes: [] }, base: "/api/projects/p1", families: [],
  info: () => ({ models: [card(1), card(2)] }) };
const panel = mod.createComparePanel(ctx);
document.body.append(panel.element);
const compares = () => requests.filter((url) => url.includes("/models/compare?"));
"""


@needs_node
def test_compare_does_not_send_the_same_pair_twice_in_a_row():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        await tick();
        const first = compares().length;
        panel.repaint();
        await tick();
        const again = compares().length;
        panel.element.querySelector(".compare-swap").click();
        await tick();
        return [first, again, compares()];
        """,
    )
    assert shown[0] == 1 and shown[1] == 1
    assert shown[2] == ["/api/projects/p1/models/compare?a=2&b=1", "/api/projects/p1/models/compare?a=1&b=2"]


@needs_node
def test_the_x_key_swaps_a_and_b_by_the_physical_key_but_not_from_a_list():
    # a Russian layout types ч on the X key; X pressed on the list of a version picks there and swaps nothing
    shown = dom_run(
        MODULE,
        WIDGET_KEYS
        + PANEL
        + """
        await tick();
        panel.element.dispatchEvent(keyEvent("keydown", "KeyX", "ч"));
        await tick();
        panel.element.querySelector("select").dispatchEvent(keyEvent("keydown", "KeyX", "x"));
        await tick();
        return { urls: compares(), title: panel.element.querySelector(".compare-swap").title };
        """,
    )
    assert shown["urls"] == [
        "/api/projects/p1/models/compare?a=2&b=1",
        "/api/projects/p1/models/compare?a=1&b=2",
    ]
    assert shown["title"] == "ui.models.compare.swap (X)"


@needs_node
def test_compare_opens_with_two_versions_that_give_the_same_kind_of_output():
    pair = dom_run(
        MODULE,
        PANEL
        + """
        await tick();
        const regions = { status: "ok", n: { images: 10 }, output: "region_probs" };
        const objects = { status: "ok", n: { images: 10 }, output: "instance_masks" };
        const mixed = [3, 2, 1].map((number) => ({ number, type: "segmentation", measure: number === 2 ? objects : regions }));
        const other = mod.createComparePanel({ ...ctx, info: () => ({ models: mixed }) });
        document.body.append(other.element);
        await tick();
        return compares().at(-1);
        """,
    )
    assert pair == "/api/projects/p1/models/compare?a=1&b=3"


@needs_node
def test_a_comparison_with_no_verdict_shows_one_empty_state_and_no_groups():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        await tick();
        await tick();
        const groups = panel.element.querySelector(".compare-groups");
        const empty = [groups.hidden, panel.element.querySelector(".compare-out").textContent.startsWith("ui.models.verdict.not_enough_data")];
        answer = { ...answer, verdict: "better" };
        panel.element.querySelector(".compare-swap").click();
        await tick();
        await tick();
        return { empty, verdict: groups.hidden, groups: requests.filter((url) => url.includes("/compare/groups?")) };
        """,
    )
    assert shown["empty"] == [True, True]
    assert shown["verdict"] is False and shown["groups"] == [
        "/api/projects/p1/models/compare/groups?a=1&b=2&by=batch"
    ]


def test_the_empty_state_of_a_comparison_is_as_wide_as_the_row():
    assert ".compare-result { inline-size: 100%; }" in read_static("css", "models.css")


@needs_node
def test_a_pair_with_an_unmeasured_version_asks_for_nothing_and_links_to_keeping_images_to_measure():
    shown = dom_run(
        MODULE,
        PANEL.replace('measure: { status: "ok", n: { images: 10 } }', "measure: null")
        + """
        await tick();
        const link = panel.element.querySelector(".reserve-link");
        return [compares().length, link?.textContent, panel.element.textContent.includes("ui.models.compare.not_measured")];
        """,
    )
    assert shown[0] == 0 and shown[2] is True
    assert shown[1] == "ui.models.boxrun.reserve"


@needs_node
def test_a_comparison_with_no_common_reference_offers_to_keep_images_to_measure_and_another_failure_does_not():
    shown = dom_run(
        MODULE,
        PANEL.replace(
            "return { ok: true, status: 200, json: async () => answer, headers: new Headers() };",
            "return { ok: false, status: 422, json: async () => globalThis.failure, headers: new Headers() };",
        ).replace(
            "const panel =",
            "globalThis.failure = { code: 'models_not_comparable', params: { reason: 'no_common_reference' } };\nconst panel =",
        )
        + """
        await tick();
        await tick();
        const reserve = panel.element.querySelectorAll(".compare-failed .reserve-link").length;
        failure = { code: 'models_not_comparable', params: { reason: 'other' } };
        panel.element.querySelector(".compare-swap").click();
        await tick();
        await tick();
        return [reserve, panel.element.querySelectorAll(".compare-failed .reserve-link").length,
          panel.element.querySelectorAll(".compare-failed").length];
        """,
    )
    assert shown == [1, 0, 1]
