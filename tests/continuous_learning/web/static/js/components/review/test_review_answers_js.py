from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "review-answers.js")

SETUP = """
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const toastTexts = () => toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim());
const requests = [], said = [], saved = [], rendered = [], forgot = [];
let fail = null;
globalThis.fetch = async (url, init) => {
  requests.push({ url, body: init.body ? JSON.parse(init.body) : null });
  if (fail) {
    return { ok: false, status: fail, json: async () => ({ error: { code: "boom", message: "no" } }),
  headers: new Headers() };
  }
  return { ok: true, status: 200, json: async () => ({ rev: 2 }), headers: new Headers() };
};
const names = { c1: "Snow", c2: "Rock" };
const shape = {
  key: "masks",
  render: (s) => rendered.push(s.selectedId),
  describe: (_, item) => `item ${item.id}`,
  waiting: (s) => s.items.filter((item) => !item.pending),
  reachable: (s) => s.items.filter((item) => !item.pending),
  classIdOf: (_, item) => item.class_id,
  operation: (_, item, reject) => ({ id: item.id, action: reject ? "reject" : "accept" }),
  words: { accepted: "w.accepted", rejected: "w.rejected", corrected: "w.corrected", next: "w.next",
    acceptedAll: "w.all", acceptedAllDone: "w.all_done", changed: "w.changed", conflict: "w.conflict" },
  notice: {},
};
const list = () => [
  { id: "a", class_id: "c1", level: "likely" },
  { id: "b", class_id: "c2", level: "uncertain" },
  { id: "c", class_id: "c1", level: "likely" },
];
const s = {
  base: "/api/projects/p1",
  shape,
  items: list(),
  edits: new Set(),
  hiddenIds: new Set(),
  revealed: new Set(),
  undoable: new Set(),
  chains: new Map(),
  selectedId: "a",
  hoverId: null,
  editing: false,
  found: { run: "run1" },
  imageId: () => "img1",
  classOf: (id) => (names[id] ? { name: names[id] } : null),
  announce: (m) => said.push(m),
  onSaved: (id) => saved.push(id),
  onChanged: () => {},
  reader: { forget: (id) => forgot.push(id), load: async () => null },
  session: { flush: async () => {}, state: () => ({ rev: 1 }), load: async () => ({ rev: 1 }), adopt: (id,
  out) => out },
};
"""


@needs_node
def test_select_marks_the_suggestion_clears_the_hover_and_can_announce_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
s.hoverId = "a";
mod.select(s, "b", true);
const first = { selected: s.selectedId, hover: s.hoverId, editing: s.editing, said: [...said] };
s.edits.add("c");
mod.select(s, "c");
return { first, editing: s.editing, said, rendered };
""",
    )

    assert shown["first"] == {"selected": "b", "hover": None, "editing": False, "said": ["item b"]}
    assert shown["editing"] is True
    assert shown["said"] == ["item b"]
    assert shown["rendered"] == ["b", "c"]


@needs_node
def test_following_gives_the_next_suggestion_else_the_previous_else_none():
    shown = dom_run(
        MODULE,
        SETUP
        + """
const only = (items) => { s.items = items; return mod.following(s, "a"); };
return {
  middle: mod.following(s, "b"),
  first: mod.following(s, "a"),
  last: mod.following(s, "c"),
  alone: only([{ id: "a", class_id: "c1", level: "likely" }]),
};
""",
    )

    assert shown == {"middle": "c", "first": "b", "last": "b", "alone": None}


@needs_node
def test_acceptable_keeps_only_the_likely_suggestions_that_are_not_on_their_way():
    ids = dom_run(
        MODULE,
        SETUP
        + """
s.items[2].pending = true;
const some = mod.acceptable(s).map((item) => item.id);
s.items[0].pending = true;
return [some, mod.acceptable(s).map((item) => item.id)];
""",
    )

    assert ids == [["a"], []]


@needs_node
def test_open_takes_the_suggestions_of_the_image_into_the_layer_and_selects_the_first():
    shown = dom_run(
        MODULE,
        SETUP
        + """
s.items = [];
s.reader.load = async (id, held) => ({ has_suggestion: true, masks: list() });
s.hiddenIds = new Set(["a", "zzz"]);
await mod.open(s, "img1");
const reading = { ids: s.items.map((i) => i.id), pending: s.items.map((i) => i.pending),
  selected: s.selectedId, hidden: [...s.hiddenIds], said: [...said] };
s.reader.load = async () => ({ has_suggestion: false });
await mod.open(s, "img1");
return { reading, none: { items: s.items.length, selected: s.selectedId, found: s.found } };
""",
    )

    assert shown["reading"] == {
        "ids": ["a", "b", "c"],
        "pending": [False, False, False],
        "selected": "a",
        "hidden": ["a"],
        "said": ["item a"],
    }
    assert shown["none"] == {"items": 0, "selected": None, "found": None}


@needs_node
def test_open_draws_nothing_when_the_image_changed_while_it_was_read():
    shown = dom_run(
        MODULE,
        SETUP
        + """
s.reader.load = async () => ({ has_suggestion: true, masks: list() });
s.imageId = () => "other";
s.items = [];
await mod.open(s, "img1");
return { items: s.items.length, rendered };
""",
    )

    assert shown == {"items": 0, "rendered": []}


@needs_node
def test_answer_moves_on_at_once_and_sends_one_review_request_with_the_run():
    shown = dom_run(
        MODULE,
        SETUP
        + """
const first = mod.answer(s, false);
const at = { selected: s.selectedId, pending: s.items[0].pending, said: [...said] };
await s.chains.get("img1");
return { first, at, requests, saved, forgot, items: s.items.map((i) => i.id),
  undoable: [...s.undoable], toasts: toastTexts() };
""",
    )

    assert shown["first"] is True
    assert shown["at"]["selected"] == "b"
    assert shown["at"]["pending"] is True
    assert shown["at"]["said"] == ["w.next"]
    assert shown["requests"] == [
        {
            "url": "/api/projects/p1/suggestions/img1/review",
            "body": {"rev": 1, "run": "run1", "ops": [{"id": "a", "action": "accept"}]},
        }
    ]
    assert shown["saved"] == ["img1"]
    assert shown["items"] == ["b", "c"]
    assert shown["undoable"] == ["img1"]
    assert shown["toasts"] == ["w.accepted"]


@needs_node
def test_answer_refuses_a_pending_suggestion_or_one_the_shape_refuses():
    shown = dom_run(
        MODULE,
        SETUP
        + """
s.items[0].pending = true;
const pending = mod.answer(s, false);
s.items[0].pending = false;
s.shape.refuse = () => true;
const refused = mod.answer(s, true);
s.shape.refuse = undefined;
s.selectedId = null;
const none = mod.answer(s, false);
return { pending, refused, none, requests: requests.length };
""",
    )

    assert shown == {"pending": False, "refused": False, "none": False, "requests": 0}


@needs_node
def test_a_failed_answer_puts_the_suggestion_back_and_says_it_was_not_saved():
    shown = dom_run(
        MODULE,
        SETUP
        + """
fail = 500;
mod.answer(s, true);
await s.chains.get("img1");
return { pending: s.items[0].pending, selected: s.selectedId, toasts: toastTexts(),
  undoable: [...s.undoable], items: s.items.length };
""",
    )

    assert shown["pending"] is False
    assert shown["selected"] == "a"
    assert shown["items"] == 3
    assert shown["undoable"] == []
    assert shown["toasts"] and shown["toasts"][0].startswith("ui.review.not_saved")


@needs_node
def test_accept_all_sends_the_likely_ones_or_every_shown_one_in_one_batch_request():
    shown = dom_run(
        MODULE,
        SETUP
        + """
const count = mod.acceptAll(s);
await s.chains.get("img1");
const empty = (() => { s.items = [{ id: "z", class_id: "c1",
  level: "uncertain" }]; return mod.acceptAll(s); })();
const every = mod.acceptAll(s, true);
return { count, empty, every, body: requests[0].body, said, items: s.items.length, toasts: toastTexts() };
""",
    )

    assert shown["count"] == 2
    assert shown["empty"] == 0
    assert shown["every"] == 1  # Shift+A: every shown one, whatever its level
    assert shown["body"]["batch"] is True
    assert shown["body"]["ops"] == [
        {"id": "a", "action": "accept"},
        {"id": "c", "action": "accept"},
    ]
    assert shown["said"] == ["w.all", "w.all"]
    assert shown["toasts"] == ["w.all_done"]


@needs_node
def test_undo_says_there_is_nothing_to_take_back_and_sends_nothing():
    shown = dom_run(
        MODULE,
        SETUP
        + """
await mod.undo(s, "img1");
return { toasts: toastTexts(), requests: requests.length };
""",
    )

    assert shown == {"toasts": ["ui.label.undo.nothing"], "requests": 0}


@needs_node
def test_undo_after_an_answer_posts_the_revision_and_reads_the_image_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
s.undoable.add("img1");
s.reader.load = async () => ({ has_suggestion: true, masks: list() });
await mod.undo(s, "img1");
return { urls: requests.map((r) => r.url), body: requests[0].body, said,
  undoable: [...s.undoable], items: s.items.length, forgot };
""",
    )

    assert shown["urls"] == ["/api/projects/p1/suggestions/img1/undo"]
    assert shown["body"] == {"rev": 1}
    assert shown["said"][0] == "ui.label.undo.done"
    assert shown["undoable"] == []
    assert shown["items"] == 3
    assert shown["forgot"] == ["img1"]


@needs_node
def test_settled_waits_for_the_answers_sent_for_the_image():
    shown = dom_run(
        MODULE,
        SETUP
        + """
mod.acceptAll(s);
const before = requests.length;
await mod.settled(s, "img1");
return [before, requests.length, await mod.settled(s, "other") ?? null];
""",
    )

    assert shown == [0, 1, None]


@needs_node
def test_each_answer_carries_the_run_of_its_own_suggestion():
    shown = dom_run(
        MODULE,
        SETUP
        + """
s.items[0].run = "text1";
s.items[2].run = "run1";
mod.answer(s, false);
await s.chains.get("img1");
s.items = list().map((item, at) => ({ ...item, pending: false, run: at === 0 ? "text1" : "run1" }));
mod.acceptAll(s);
await s.chains.get("img1");
return requests.map((request) => request.body.ops);
""",
    )

    assert shown == [
        [{"id": "a", "action": "accept", "run": "text1"}],
        [{"id": "a", "action": "accept", "run": "text1"}, {"id": "c", "action": "accept", "run": "run1"}],
    ]
