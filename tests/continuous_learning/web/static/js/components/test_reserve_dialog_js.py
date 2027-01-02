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
def test_an_image_holding_an_object_nobody_confirmed_is_not_counted_to_keep():
    expression = (
        "[{boxes: 2, reference: null, label: null}, {boxes: 2, held: 2, reference: null, label: null},"
        " {boxes: 3, held: 1, reference: null, label: null}, {boxes: 0, reference: null, label: {class_id: 'c1'}},"
        " {boxes: 1, reference: {class_id: 'c1'}, label: null}].map(canReserve)"
    )
    found = node_json(("components", "reserve-dialog.js"), "canReserve", expression)
    assert found == [True, False, False, True, False]  # as the server: a held box keeps the image teaching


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


RESERVE_PAGE = """
const region = document.createElement("div");
region.setAttribute("id", "toasts");
document.body.append(region);
Element.prototype.close = function () { this.open = false; };
const asked = [];
let preview = { images: 5, per_class: { c1: 3, c2: 2 }, kept: { c1: 3, c2: 2 }, floor: 2 };
globalThis.fetch = async (url, init) => {
  const body = init?.body ? JSON.parse(init.body) : null;
  asked.push([init?.method ?? "GET", String(url), body]);
  const answer = String(url).includes("/preview") ? preview : { updated: body?.image_ids ?? ["i1"] };
  return { ok: true, status: 200, headers: new Headers(), json: async () => answer };
};
const project = { id: "p1", type: "classification", classes: [{ id: "c1", name: "cat" }, { id: "c2", name: "dog" }] };
const dialog = () => document.body.querySelector("dialog, .dialog") ?? document.body.lastElementChild;
const confirm = () => dialog().querySelector(".dialog-foot").querySelector(".btn-primary").click();
"""


@needs_node
def test_the_share_dialog_reads_what_each_share_keeps_and_warns_before_a_class_stays_too_small():
    shown = dom_run(
        ("components", "reserve-dialog.js"),
        RESERVE_PAGE
        + """
        mod.startReserveShare({ project, onDone() {} });
        await tick();
        const note = () => dialog().querySelector("#reserve-preview").querySelectorAll("p").map((line) => line.textContent);
        const enough = note();
        preview = { images: 4, per_class: { c1: 3, c2: 1 }, kept: { c1: 3, c2: 1 }, floor: 2 };
        const select = dialog().querySelector("#reserve-share");
        select.value = "40";
        select.dispatchEvent(new Event("change"));
        await tick();
        return { enough, short: note(), previews: asked.map((call) => call[1]).filter((url) => url.includes("/preview")) };
        """,
    )
    assert shown["enough"][-1] == "ui.reference.reserve.enough"
    assert shown["short"][-1] == "ui.reference.reserve.too_few"
    base = "/api/projects/p1/types/classification/labels/reserve/preview?percent="
    assert shown["previews"] == [base + "20", base + "40"]


@needs_node
def test_keeping_the_selected_images_sends_their_ids_and_the_toast_undoes_it():
    shown = dom_run(
        ("components", "reserve-dialog.js"),
        RESERVE_PAGE
        + """
        const kept = [];
        const images = [{ id: "i1", label: { class_id: "c1" } }, { id: "i2", label: { class_id: "c2" } }];
        mod.startReserveSelected({ project, images, onDone: (ids) => kept.push(ids) });
        confirm();
        await tick();
        await tick();
        const action = [...document.querySelectorAll("button")].find((button) => button.textContent === "ui.reference.reserve.undo");
        action.click();
        await tick();
        await tick();
        return { posts: asked.filter(([method]) => method === "POST"), kept, undo: action !== undefined };
        """,
    )
    root = "/api/projects/p1/types/classification/labels/"
    assert [post[1] for post in shown["posts"]] == [root + "reserve", root + "promote"]
    assert all(post[2] == {"image_ids": ["i1", "i2"]} for post in shown["posts"])
    assert shown["kept"] == [["i1", "i2"], ["i1", "i2"]]


@needs_node
def test_keep_is_off_while_the_share_would_keep_nothing():
    shown = dom_run(
        ("components", "reserve-dialog.js"),
        RESERVE_PAGE
        + """
        preview = { images: 0, per_class: {}, kept: {}, floor: 2 };
        mod.startReserveShare({ project, onDone() {} });
        await tick();
        const keep = () => dialog().querySelector(".dialog-foot").querySelector(".btn-primary").disabled;
        const nothing = keep();
        preview = { images: 4, per_class: { c1: 2, c2: 2 }, kept: { c1: 2, c2: 2 }, floor: 2 };
        const select = dialog().querySelector("#reserve-share");
        select.value = "40";
        select.dispatchEvent(new Event("change"));
        await tick();
        return [nothing, keep()];
        """,
    )
    assert shown == [True, False]


@needs_node
def test_keeping_a_selection_names_the_in_progress_images_and_the_ones_left_to_teach():
    shown = dom_run(
        ("components", "reserve-dialog.js"),
        RESERVE_PAGE
        + """
        globalThis.fetch = async (url, init) => {
          const body = init?.body ? JSON.parse(init.body) : null;
          const answer = { updated: ["i1"], failed: [{ image_id: "i2", code: "last_example", params: { image: "i2", class: "c2" } }] };
          return { ok: true, status: 200, headers: new Headers(), json: async () => (body ? answer : {}) };
        };
        const images = [{ id: "i1", boxes: 2, status: "complete" }, { id: "i2", boxes: 1, status: "in_progress" }];
        mod.startReserveSelected({ project, images, onDone() {} });
        const lines = [...dialog().querySelectorAll("p")].map((line) => line.textContent).filter(Boolean);
        confirm();
        await tick();
        await tick();
        return { lines, toast: document.querySelector("#toasts").textContent, none: mod.keptBackText([{ code: "not_reservable" }], []) };
        """,
    )
    assert shown["lines"] == [
        "ui.reference.reserve.body",
        "ui.reference.reserve.keeps_one",
        "ui.reference.reserve.in_progress",
        "ui.reference.reserve.effect",
    ]
    assert (
        "ui.reference.reserve.done" in shown["toast"] and "ui.reference.reserve.kept_back" in shown["toast"]
    )
    assert shown["none"] == "ui.reference.reserve.refused"  # refused by the server: said, never silent
