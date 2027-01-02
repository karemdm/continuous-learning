from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-paint.js")

SETUP = """
const node = (tag, attrs = {}, ...kids) => {
  const made = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) made.setAttribute(key, value);
  made.append(...kids);
  return made;
};
const root = node(
  "div", {},
  node("div", { id: "label-save" }),
  node("div", { id: "label-canvas" }),
  node("div", { id: "label-note", hidden: "" }),
  node("span", { id: "label-next-ready", hidden: "" }),
  node("span", { id: "label-zoom" }),
  node("button", { id: "label-fit" }),
  node("button", { id: "label-zoom-out" }),
  node("div", { id: "label-live" }),
);
const make = (extra = {}) => ({
  q: (selector) => root.querySelector(selector),
  say: (key, params) => (params ? `${key}:${JSON.stringify(params)}` : key),
  session: { flush: () => "flushed", state: (id) => ({ id, complete: false, absent: false }) },
  queue: { current: () => ({ id: "i1" }) },
  retryLast: null,
  ...extra,
});
"""


@needs_node
def test_go_to_changes_the_address_of_the_page():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        globalThis.location = { hash: "#/old" };
        mod.goTo("#/projects");
        return location.hash;
        """,
    )
    assert shown == "#/projects"


@needs_node
def test_the_state_of_the_image_comes_from_the_session_and_is_null_before_it_is_read():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const known = mod.currentState(make());
        const none = mod.currentState(make({ queue: { current: () => null } }));
        return { known, none };
        """,
    )
    assert shown == {"known": {"id": "i1", "complete": False, "absent": False}, "none": None}


@needs_node
def test_the_save_state_shows_saving_then_saved_and_keeps_the_draw_bar_in_step():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const draw = { save: node("span") };
        const s = make({ draw });
        const holder = root.querySelector("#label-save");
        mod.paintSave(s, "saving");
        const saving = [holder.dataset.state, holder.textContent, draw.save.getAttribute("data-state"),
          draw.save.querySelectorAll(".draw-saving").length];
        mod.paintSave(s, "saved");
        const saved = [holder.dataset.state, holder.textContent, draw.save.getAttribute("data-state"),
          holder.querySelectorAll("svg").length];
        return { saving, saved, retry: s.retryLast };
        """,
    )
    assert shown["saving"] == ["saving", "ui.label.save.saving", "saving", 1]
    assert shown["saved"] == ["saved", "ui.label.save.saved", "saved", 1]
    assert shown["retry"] is None


@needs_node
def test_a_copy_waiting_for_keep_says_not_saved_yet_with_no_check_or_spinner():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const draw = { save: node("span") };
        const holder = root.querySelector("#label-save");
        mod.paintSave(make({ draw }), "pending");
        return [holder.dataset.state, holder.textContent, holder.querySelectorAll("svg").length,
          draw.save.getAttribute("data-state"), draw.save.childNodes.length];
        """,
    )
    assert shown == ["pending", "ui.label.save.pending", 0, "pending", 0]


@needs_node
def test_a_failed_save_offers_a_retry_that_flushes_the_session():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const draw = { save: node("span") };
        const s = make({ draw });
        const holder = root.querySelector("#label-save");
        holder.hidden = true;  // no image on screen yet: a failed write still shows
        mod.paintSave(s, "error", { status: 0, code: "network", message: "offline" });
        const button = holder.querySelector("button");
        return {
          state: holder.dataset.state,
          hidden: holder.hidden,
          text: holder.children[1].textContent,
          button: button.textContent,
          draw: draw.save.getAttribute("data-state"),
          retry: s.retryLast(),
        };
        """,
    )
    assert shown == {
        "state": "error",
        "hidden": False,
        "text": "ui.label.save.offline",
        "button": "ui.retry",
        "draw": "error",
        "retry": "flushed",
    }


@needs_node
def test_a_save_that_failed_because_the_project_is_gone_links_to_the_projects():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        const holder = root.querySelector("#label-save");
        mod.paintSave(s, "error", { status: 404, code: "project_not_found", message: "gone" });
        const link = holder.querySelector("a");
        return {
          buttons: holder.querySelectorAll("button").length,
          link: [link.textContent, link.getAttribute("href")],
        };
        """,
    )
    assert shown == {"buttons": 0, "link": ["ui.nav.go_projects", "#/projects"]}


@needs_node
def test_the_help_note_is_rewritten_with_a_button_that_hides_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const note = root.querySelector("#label-note");
        note.hidden = false;
        mod.paintHelp(make());
        const before = [note.children.map((c) => c.textContent), note.hidden];
        note.querySelector("button").click();
        return { before, after: note.hidden };
        """,
    )
    assert shown["before"] == [["ui.boxes.help", "ui.close"], False]
    assert shown["after"] is True


@needs_node
def test_next_image_ready_shows_and_hides_its_mark():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const mark = root.querySelector("#label-next-ready");
        mod.paintNextReady(make(), true);
        const on = [mark.hidden, mark.textContent];
        mod.paintNextReady(make(), false);
        return { on, off: [mark.hidden, mark.children.length] };
        """,
    )
    assert shown == {"on": [False, "ui.sam.next_ready"], "off": [True, 0]}


@needs_node
def test_zoom_is_written_and_the_fit_and_zoom_out_buttons_follow_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const zooms = [];
        const s = make({
          editor: { setZoom: (z) => zooms.push(["editor", z]) },
          review: { setZoom: (z) => zooms.push(["review", z]) },
          errorLayer: { setZoom: (z) => zooms.push(["errors", z]) },
        });
        const buttons = () => ["#label-fit", "#label-zoom-out"].map((id) => root.querySelector(id).disabled);
        mod.paintZoom(s, 1);
        const fit = buttons();
        mod.paintZoom(s, 2);
        return { fit, zoomed: buttons(), text: root.querySelector("#label-zoom").textContent, zooms };
        """,
    )
    assert shown["fit"] == [True, True]
    assert shown["zoomed"] == [False, False]
    assert shown["text"] != ""
    assert shown["zooms"][-3:] == [["editor", 2], ["review", 2], ["errors", 2]]


@needs_node
def test_announce_writes_the_sentence_in_the_live_strip():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.announce(make(), "Box added");
        return root.querySelector("#label-live").textContent;
        """,
    )
    assert shown == "Box added"


BUTTONS = """
const span = (cls = "") => node("span", cls ? { class: cls } : {});
const clear = node("button", { id: "label-clear" }, span());
root.append(clear);
const complete = node("button", { class: "btn btn-primary" }, span("label-long"), span("label-short"));
const withButtons = (boxes, state) => make({
  redo: node("button", {}, span()),
  fillButton: node("button", {}, span(), span("label-fill-value")),
  fill: 40,
  completeButton: complete,
  editor: { boxes: () => boxes },
  session: { state: () => state },
});
"""


@needs_node
def test_the_buttons_of_the_bar_carry_their_names_and_hints():
    shown = dom_run(
        MODULE,
        SETUP
        + BUTTONS
        + """
        const s = withButtons([], { complete: false });
        mod.paintButtons(s);
        return {
          fill: [s.fillButton.querySelector("span").textContent, s.fillButton.title,
            s.fillButton.querySelector(".label-fill-value").textContent],
          clear: [clear.title, clear.getAttribute("aria-label")],
          redo: s.redo.title,
        };
        """,
    )
    assert shown["fill"][1:] == ["ui.boxes.fill_hint", "40%"]  # the value alone, for a narrow bar
    assert shown["clear"] == ["ui.boxes.delete_hint", "ui.boxes.delete"]
    assert shown["redo"] == "ui.boxes.redo_hint"


@needs_node
def test_the_complete_button_names_its_action_mark_complete_or_reopen_at_every_width():
    shown = dom_run(
        MODULE,
        SETUP
        + BUTTONS
        + """
        const read = () => [
          complete.disabled,
          complete.hasAttribute("aria-pressed"),
          complete.classList.contains("btn-primary"),
          complete.classList.contains("btn-secondary"),
          complete.querySelector(".label-long").textContent,
          complete.querySelector(".label-short").textContent,
          complete.title,
        ];
        mod.paintButtons(withButtons([{ id: "b1" }], { complete: false }));
        const open = read();
        mod.paintButtons(withButtons([{ id: "b1" }], { complete: true }));
        const done = read();
        mod.paintButtons(withButtons([], null));
        return { open, done, unknown: complete.disabled };
        """,
    )
    mark = ["ui.boxes.complete.mark", "ui.boxes.complete.mark_short"]
    reopen = ["ui.boxes.complete.reopen"] * 2
    # the strip above the image says the state, so the button never repeats it as a pressed toggle
    assert shown["open"] == [False, False, True, False, *mark, "ui.boxes.complete.hint"]
    assert shown["done"] == [False, False, False, True, *reopen, "ui.boxes.complete.hint_done"]
    assert shown["unknown"] is True


@needs_node
def test_the_mask_bar_follows_the_version_of_the_suggestions_on_screen():
    found = dom_run(
        MODULE,
        SETUP
        + """
const said = [];
const bar = {
  setScored: (on) => said.push(["scored", on]),
  setSource: (model) => said.push(["source", model]),
  setScores: () => {}, value: () => 0, setTally: () => {}, reserve: () => {},
};
const review = (model, scored) => ({
  model: () => model, scored: () => scored, scores: () => [], tally: () => ({ shown: 1, total: 1 }),
  acceptable: () => 0, setThreshold: () => {},
});
const paint = (model, scored) => mod.paintThreshold(make({
  shaped: true, scopeScored: true, loadedModel: 2, appliedThreshold: 0, threshold: bar,
  review: review(model, scored), queue: { current: () => ({ id: "i1" }), update: () => {} },
}));
paint(1, false);
paint(2, true);
paint(null, false);
return said;
""",
    )
    assert found == [
        ["scored", False],
        ["source", 1],
        ["scored", True],
        ["source", None],
        ["scored", True],
        ["source", None],
    ]


@needs_node
def test_the_tile_keeps_its_suggestion_while_the_boxes_of_the_image_load_and_loses_it_once_all_are_answered():
    cleared = dom_run(
        MODULE,
        SETUP
        + """
const updates = [];
const bar = { setScores: () => {}, value: () => 0, setTally: () => {}, reserve: () => {} };
const image = { id: "i1", suggestion: { level: "uncertain" } };
const queue = { current: () => image, update: (id, next) => updates.push([id, next]) };
const state = make({ threshold: bar, answeredFor: null, queue });
const paint = (total) => {
  state.review = { tally: () => ({ shown: total, total }), acceptable: () => 0 };
  mod.paintThreshold(state);
  return updates.length;
};
return [paint(0), paint(2), paint(0), updates];
""",
    )
    # 0 boxes before the suggestions load is not an answer: the tile keeps its class and level
    assert cleared == [0, 0, 1, [["i1", {"suggestion": None}]]]
