# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_share_to_keep_names_the_classes_that_would_be_too_few_to_measure():
    names = '{c1: "circle", c2: "square"}'
    expression = (
        "[shareSummary({images: 9, per_class: {c2: 3, c1: 3}, kept: {c1: 3, c2: 12, c3: 0}, floor: 10},"
        f" {names}).short, shareSummary({{images: 3, per_class: {{c1: 3}}, kept: {{c1: 3}}, floor: null}},"
        f" {names}).short,"
        f" shareSummary({{images: 0, per_class: {{}}, kept: {{}}, floor: 10}}, {names}).short]"
    )
    summaries = node_json(("components", "reserve-dialog.js"), "shareSummary", expression)
    # a class below the floor is named; one that reaches it, or keeps nothing, is not; no floor, no warning
    assert summaries == [["circle"], [], []]


@needs_node
def test_a_typed_share_to_keep_is_a_whole_number_from_5_to_90():
    expression = "['5', ' 90 ', '20', '4', '91', '12.5', '1e1', '', 'abc', '-10'].map(parseShare)"
    shares = node_json(("components", "reserve-dialog.js"), "parseShare", expression)
    assert shares == [5, 90, 20, None, None, None, None, None, None, None]
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text("utf-8"))
        assert (
            "{min}" in texts["ui.reference.reserve.typed_invalid"]
            and "{max}" in texts["ui.reference.reserve.typed"]
        )


@needs_node
def test_the_dialog_offers_the_shares_and_a_typed_one_that_is_checked_before_anything_is_sent():
    shown = dom_run(
        ("components", "reserve-dialog.js"),
        """
        const region = document.createElement("div");
        region.setAttribute("id", "toasts");
        document.body.append(region);
        Element.prototype.close = function () { this.open = false; };
        const asked = [];
        globalThis.fetch = async (url, init) => {
          asked.push([init?.method ?? "GET", String(url), init?.body ? JSON.parse(init.body) : null]);
          const answer = init?.method === "POST" ? { updated: ["i1", "i2"] } : { images: 2, per_class: {}, floor: null, kept: {} };
          return { ok: true, status: 200, headers: new Headers(), json: async () => answer };
        };
        const done = [];
        mod.startReserveShare({ project: { id: "p1", type: "classification", classes: [] }, onDone: (ids) => done.push(ids) });
        await tick();
        const dialog = document.body.querySelector("dialog, .dialog") ?? document.body.lastElementChild;
        const select = dialog.querySelector("#reserve-share");
        const typed = dialog.querySelector("#reserve-typed");
        const box = dialog.querySelector(".reserve-other");
        const confirm = () => dialog.querySelector(".dialog-foot").querySelector(".btn-primary").click();
        const options = [...select.querySelectorAll("option")].map((item) => item.getAttribute("value"));
        const before = [select.value, box.hidden];
        select.value = "other";
        select.dispatchEvent(new Event("change"));
        const typedShown = [box.hidden, typed.value];
        typed.value = "4";
        typed.dispatchEvent(new Event("input"));
        const bad = [typed.getAttribute("aria-invalid"), dialog.querySelector("#reserve-typed-error").textContent];
        const sentBefore = asked.filter(([method]) => method === "POST").length;
        confirm();
        await tick();
        const afterBad = asked.filter(([method]) => method === "POST").length;
        typed.value = "30";
        typed.dispatchEvent(new Event("input"));
        confirm();
        await tick();
        await tick();
        return { options, before, typedShown, bad, sentBefore, afterBad, posts: asked.filter(([method]) => method === "POST"), done };
        """,
    )
    assert shown["options"] == ["10", "20", "30", "40", "50", "other"]
    assert shown["before"] == ["20", True]  # the default share, the typed box hidden
    assert shown["typedShown"] == [False, "20"]
    assert shown["bad"][0] == "true" and shown["bad"][1] == "ui.reference.reserve.typed_invalid"
    assert shown["afterBad"] == shown["sentBefore"]  # a share out of range sends nothing
    assert shown["posts"] == [
        ["POST", "/api/projects/p1/types/classification/labels/reserve", {"percent": 30}]
    ]
    assert shown["done"] == [["i1", "i2"]]
