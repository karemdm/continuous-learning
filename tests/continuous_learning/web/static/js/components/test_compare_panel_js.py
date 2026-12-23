# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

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
