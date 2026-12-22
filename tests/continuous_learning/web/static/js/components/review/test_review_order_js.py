# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "review-order.js")

ORDER = """
const select = document.createElement("select");
Object.defineProperty(select, "options", { get: () => select.children.map((o) => Object.assign(o, { value: o.getAttribute("value") ?? o.value })) });
const s = {
  ordering: true, orderReady: null, state: { segment: "to_label", order: "default" }, closed: 0,
  orderBox: document.createElement("div"), orderInfo: document.createElement("button"), orderLabel: document.createElement("label"),
  orderSelect: select, orderHelp: document.createElement("div"),
};
s.orderPopover = { close: () => { s.closed += 1; } };
const read = () => ({
  hidden: s.orderBox.hidden, marked: s.orderInfo.classList.contains("is-marked"), closed: s.closed,
  options: s.orderSelect.children.map((option) => [option.textContent, option.getAttribute("title")]),
  help: s.orderHelp.children.map((line) => line.textContent),
});
"""


@needs_node
def test_the_order_menu_explains_each_option_in_words_and_says_when_the_order_is_not_ready():
    shown = dom_run(
        MODULE,
        ORDER
        + """
        mod.paintOrder(s);
        const usual = read();
        Object.assign(s, { orderReady: false, state: { segment: "review", order: "useful" } });
        mod.paintOrder(s);
        const waiting = read();
        s.state = { segment: "labeled", order: "useful" };
        mod.paintOrder(s);
        return { usual, waiting, labeled: read() };
        """,
    )
    usual, waiting, labeled = shown["usual"], shown["waiting"], shown["labeled"]
    assert usual["options"] == [
        ["ui.review.order.to_label", "ui.review.order.help_to_label"],
        ["ui.review.order.useful", "ui.review.order.help_useful"],
    ]
    assert usual["help"] == ["ui.review.order.help_to_label", "ui.review.order.help_useful"]
    assert not usual["hidden"] and not usual["marked"]
    assert waiting["help"][-1] == "ui.review.order.not_ready" and waiting["marked"]
    assert waiting["options"][0] == ["ui.review.order.review", "ui.review.order.help_review"]
    assert labeled["hidden"] and labeled["closed"] == 1


@needs_node
def test_an_anomaly_type_adds_most_different_first_to_the_review_only():
    shown = dom_run(
        MODULE,
        ORDER
        + """
        s.different = true;
        Object.assign(s, { state: { segment: "review", order: "different" } });
        mod.paintOrder(s);
        const review = { ...read(), value: s.orderSelect.value };
        s.state = { segment: "to_label", order: "different" };
        mod.paintOrder(s);
        return { review, toLabel: { ...read(), value: s.orderSelect.value } };
        """,
    )
    assert shown["review"]["options"][-1] == ["ui.review.order.different", "ui.review.order.help_different"]
    assert (
        shown["review"]["help"][-1] == "ui.review.order.help_different"
        and shown["review"]["value"] == "different"
    )
    assert len(shown["toLabel"]["options"]) == 2 and shown["toLabel"]["value"] == "default"
