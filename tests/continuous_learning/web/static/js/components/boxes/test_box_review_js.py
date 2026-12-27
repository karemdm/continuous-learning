from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "boxes", "box-review-api.js")
BOXES = STATIC_DIR.joinpath("js", "components", "boxes").as_uri()

SETUP = """
globalThis.CSS = { escape: (v) => String(v) };
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const st = await import("BOXES_URL/box-review-state.js");
const ans = await import("BOXES_URL/box-review-answers.js");
const said = [], picked = [], hovered = [], saved = [], requests = [], forgot = [];
let rev = 1;
globalThis.fetch = async (url, init) => {
  requests.push({ url, body: init.body ? JSON.parse(init.body) : null });
  return { ok: true, status: 200, json: async () => ({ rev: ++rev }), headers: new Headers() };
};
const s = st.createReviewState({
  host: document.createElement("div"), projectId: "p", type: "detection",
  session: { flush: async () => {}, state: () => ({ rev: 1 }), load: async () => ({ rev: 1 }),
    adopt: (id, out) => out },
  classOf: (id) => ({ c1: { name: "Snow", color: "#fff" }, c2: { name: "Rock", color: "#000" } })[id],
  imageId: () => "img", onChange: () => {}, onSaved: (id, out) => saved.push(id),
  onChanged: () => {}, announce: (m) => said.push(m), onPick: (id) => picked.push(id),
  onHover: (id) => hovered.push(id),
});
s.shape = ans.BOX_SHAPE;
s.size = { width: 100, height: 100 };
s.reader = { load: async () => null, forget: (id) => forgot.push(id), clear: () => forgot.push("all") };
s.items = [
  { id: "a", bbox: [0, 0, 0.5, 0.5], class_id: "c1", score: 0.9, level: "likely" },
  { id: "b", bbox: [0.1, 0.1, 0.2, 0.2], class_id: "c2", score: 0.3, level: "uncertain" },
  { id: "c", bbox: [0.6, 0.6, 0.2, 0.2], class_id: "c1", score: 0.8, level: "likely", pending: true },
];
s.selectedId = "a";
const api = mod.REVIEW_API;
""".replace("BOXES_URL", BOXES)


@needs_node
def test_two_fast_undos_of_a_review_answer_send_one_request_and_the_second_finds_nothing_to_undo():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        api.rejectOne(s, "b");
        await s.chains.get("img");
        requests.length = 0;
        const first = api.undo(s, "img");
        const second = api.undo(s, "img");
        await Promise.all([first, second]);
        return { urls: requests.map((r) => r.url), toasts: toasts.textContent };
        """,
    )
    assert len(shown["urls"]) == 1 and shown["urls"][0].endswith("/suggestions/img/undo")
    assert "ui.label.undo.nothing" in shown["toasts"]


@needs_node
def test_taking_an_answer_back_closes_its_message_with_undo():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        api.rejectOne(s, "b");
        await s.chains.get("img");
        const before = toasts.querySelectorAll(".toast").map((n) => n.textContent);
        await api.undo(s, "img");
        return { before, after: toasts.querySelectorAll(".toast").map((n) => n.textContent) };
        """,
    )
    assert any("ui.label.undo" in text for text in shown["before"])
    assert shown["after"] == []


@needs_node
def test_a_moved_suggestion_keeps_its_place_when_another_one_is_selected():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        api.setEditing(s, true);
        api.nudge(s, 10, 0);
        const during = [s.editing, s.edits.has("a")];
        api.select(s, "b");
        const away = [s.editing, s.edits.has("a"), s.selectedId];
        api.select(s, "a");
        const back = [s.editing, s.edits.has("a")];
        return { during, away, back };
        """,
    )
    assert shown["during"] == [True, True]
    assert shown["away"] == [False, True, "b"]
    assert shown["back"] == [True, True]


@needs_node
def test_rejecting_the_selected_suggestion_answers_it_with_a_reject():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        api.select(s, "b");
        api.reject(s);
        await s.chains.get("img");
        return requests.map((r) => r.body.ops);
        """,
    )
    assert shown == [[{"id": "b", "action": "reject"}]]
