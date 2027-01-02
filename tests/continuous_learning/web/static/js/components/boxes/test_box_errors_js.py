# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import WIDGET_KEYS, needs_node, node_json

MODULE = ("components", "boxes", "box-errors.js")


@needs_node
def test_the_errors_view_asks_for_what_is_filtered():
    names = "errorsQuery, countParts, KINDS"
    state = "{threshold: null, classId: '', kinds: new Set(KINDS), sort: 'worst', offset: 0}"
    some = "{threshold: 0.5, classId: 'c1', kinds: new Set(['missed', 'extra']), sort: 'missed', offset: 50}"
    expression = (
        f"[errorsQuery({state}), errorsQuery({some}), countParts({{extra: 2, missed: 1, duplicate: 0}})]"
    )
    plain, filtered, parts = node_json(MODULE, names, expression)
    assert plain == "sort=worst&offset=0&limit=50"
    assert filtered == "threshold=0.5&class_id=c1&kind=extra&kind=missed&sort=missed&offset=50&limit=50"
    assert parts == [{"kind": "extra", "count": 2}, {"kind": "missed", "count": 1}]


@needs_node
def test_the_errors_view_moves_with_j_k_and_the_arrows_by_the_physical_key():
    # J and K by the key itself (a Russian layout types о and л), the arrows, never with Ctrl
    found = dom_run(
        MODULE,
        WIDGET_KEYS
        + """
        return [
          mod.moveWithKey(3, 0, keyPress("KeyJ", "о")), mod.moveWithKey(3, 2, keyPress("ArrowRight", "ArrowRight")),
          mod.moveWithKey(3, 1, keyPress("KeyK", "л")), mod.moveWithKey(0, 0, keyPress("KeyJ", "j")),
          mod.moveWithKey(3, 1, keyPress("KeyX", "x")), mod.moveWithKey(3, 1, keyPress("KeyJ", "j", { ctrlKey: true })),
        ];
        """,
    )
    assert found == [1, 2, 0, None, None, None]


VIEW = """
globalThis.HTMLInputElement = class {};
globalThis.HTMLSelectElement = class {};
const requests = [];
const page = { saved_threshold: 0.3, threshold: 0.3, total: 1, counts_by_kind: { extra: { boxes: 1 } }, images: [
  { image_id: "i1", counts: { extra: 1 }, errors: [{ kind: "extra", prediction: 0, class: "c1" }],
    reference: [], model: [{ bbox: [0.1, 0.1, 0.2, 0.2], class: "c1" }] }] };
globalThis.fetch = async (url, init = {}) => {
  requests.push([init.method ?? "GET", String(url)]);
  return { ok: true, status: 200, json: async () => page, headers: new Headers() };
};
const view = mod.createBoxErrors({ base: "/api/projects/p1", number: 2, classes: [{ id: "c1", name: "cat", color: "#f00" }] });
document.body.append(view.element);
await view.open();
"""


@needs_node
def test_the_errors_view_only_reads_and_never_promotes_or_saves_a_threshold():
    shown = dom_run(
        MODULE,
        VIEW
        + """
        const slider = view.element.querySelector("input[type=range]");
        slider.value = "0.6";
        slider.dispatchEvent(new Event("change"));
        await tick();
        view.element.querySelector(".errors-kind").click();
        await tick();
        view.element.querySelectorAll("select")[1].dispatchEvent(new Event("change"));
        await tick();
        view.element.querySelectorAll(".errors-modes button").forEach((button) => button.click());
        return requests;
        """,
    )
    assert len(shown) == 4 and {method for method, _ in shown} == {"GET"}
    assert all(url.startswith("/api/projects/p1/models/2/errors?") for _, url in shown)
    assert "threshold=0.6" in shown[1][1]


@needs_node
def test_the_digit_keys_turn_a_kind_off_and_the_line_of_keys_names_the_keys():
    # Digit1 is the first kind on any layout (a French keyboard types & there); H held hides the boxes
    shown = dom_run(
        MODULE,
        WIDGET_KEYS
        + VIEW
        + """
        const chip = () => view.element.querySelector(".errors-kind").getAttribute("aria-pressed");
        const before = chip();
        view.element.dispatchEvent(keyEvent("keydown", "Digit1", "&"));
        await tick();
        const viewer = view.element.querySelector(".errors-viewer");
        view.element.dispatchEvent(keyEvent("keydown", "KeyH", "h"));
        const hidden = viewer.classList.contains("errors-hide");
        view.element.dispatchEvent(keyEvent("keyup", "KeyH", "h"));
        return { before, after: chip(), hidden, shown: viewer.classList.contains("errors-hide"), kinds: requests.at(-1)[1] };
        """,
    )
    assert shown["before"] == "true" and shown["after"] == "false"
    assert "kind=extra" not in shown["kinds"]
    assert shown["hidden"] is True and shown["shown"] is False


@needs_node
def test_the_errors_view_loads_the_8_bit_view_of_each_image():
    shown = dom_run(
        MODULE,
        VIEW
        + """
        return view.element.querySelectorAll(".errors-viewer img").map((image) => image.src);
        """,
    )
    assert shown == ["/api/images/i1/view", "/api/images/i1/view"]


@needs_node
def test_got_it_keeps_the_recorded_strip_hidden_on_the_next_visit():
    shown = dom_run(
        MODULE,
        VIEW
        + """
        const first = view.element.querySelector(".errors-strip");
        const before = first.hidden;
        first.querySelector("button").click();
        const again = mod.createBoxErrors({ base: "/api/projects/p1", number: 2, classes: [] });
        return [before, first.hidden, again.element.querySelector(".errors-strip").hidden];
        """,
    )
    assert shown == [False, True, True]
