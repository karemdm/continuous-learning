from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import WIDGET_KEYS, needs_node

MODULE = ("components", "boxes", "box-batch.js")

SETUP = """
globalThis.Image = class { addEventListener() {} };
const calls = [];
let respond = () => ({});
globalThis.fetch = async (path, init = {}) => {
  calls.push({ path, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : null });
  const out = respond(path, init);
  const status = out?.status ?? 200;
  return { status, ok: status < 400, headers: { get: () => null }, json: async () => out?.body ?? out };
};
const boxes = [
  { id: "b1", image_id: "i1", class_id: "c1", bbox: [0.1, 0.1, 0.2, 0.2] },
  { id: "b2", image_id: "i2", class_id: "c2", bbox: [0.5, 0.5, 0.3, 0.3] },
];
const BASE = "/api/projects/p1/types/detection";
const done = [];
const open = (over = {}) => mod.openBoxBatch({
  base: BASE, scope: { task: null, job: null }, likely: { boxes: 12, images: 5 },
  className: (id) => `Class ${id}`, onDone: (result, undone) => done.push({ result, undone }), ...over,
});
const dialog = () => document.body.querySelector("dialog");
const sampleButton = () => dialog().querySelector(".batch-form .btn");
const waitFor = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const sample = async (list = boxes) => {
  respond = (path) => (path.includes("/suggestions/sample") ? { boxes: list, masks: list }
    : { k: 5, unchecked: 10, most: 2 });
  sampleButton().click();
  await tick();
  await tick();
};
const query = (path) => Object.fromEntries(new URL(path, "http://x").searchParams);
"""


@needs_node
def test_the_dialog_for_boxes_has_the_example_option_and_the_one_for_masks_does_not():
    script = (
        SETUP
        + """
    open();
    const plain = { title: dialog().querySelector(".dialog-title").textContent,
      example: dialog().querySelector("#batch-example") !== null };
    open({ shaped: true });
    const shaped = { title: dialog().querySelector(".dialog-title").textContent,
      example: dialog().querySelector("#batch-example") !== null };
    return { plain, shaped };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "plain": {"title": "ui.boxbatch.title", "example": True},
        "shaped": {"title": "ui.maskbatch.title", "example": False},
    }


@needs_node
def test_drawing_a_sample_asks_for_a_third_of_the_likely_suggestions_in_the_scope_and_shows_a_card_for_each():
    script = (
        SETUP
        + """
    open({ scope: { task: 3, job: 7 } });
    await sample();
    return {
      sizes: [5, 12, 39, 200].map(mod.sampleSize),
      request: query(calls.at(-1).path), cards: dialog().querySelectorAll(".batch-card").length,
      names: [...dialog().querySelectorAll(".batch-class")].map((n) => n.textContent),
      crops: dialog().querySelectorAll("canvas.batch-crop").length,
        verdict: dialog().querySelector(".batch-verdict").textContent,
      shown: dialog().querySelector(".batch-sample").hidden,
    };
    """
    )
    found = dom_run(MODULE, script)
    request = found["request"]
    assert (request["level"], request["n"], request["task"], request["job"]) == ("likely", "10", "3", "7")
    assert found["sizes"] == [5, 10, 13, 30]  # a third, from 10 up to 30, never more than the batch
    assert request["seed"].isdigit()
    assert found["cards"] == 2 and found["names"] == ["Class c1", "Class c2"] and found["crops"] == 2
    assert found["verdict"] == "ui.boxbatch.bound.none" and found["shown"] is False


@needs_node
def test_an_empty_sample_says_so_and_a_failed_one_shows_the_error():
    script = (
        SETUP
        + """
    open();
    await sample([]);
    const empty = dialog().querySelector(".batch-sample p").textContent;
    respond = () => ({ status: 500, body: { code: "unknown", params: {}, detail: "Sampling failed" } });
    sampleButton().click();
    await tick();
    await tick();
    return { empty, error: dialog().querySelector(".batch-sample .notice-error").textContent,
      enabled: !sampleButton().disabled };
    """
    )
    assert dom_run(MODULE, script) == {
        "empty": "ui.boxbatch.sample_empty",
        "error": "Sampling failed",
        "enabled": True,
    }


@needs_node
def test_marking_a_suggestion_pressed_and_the_bound_of_the_checked_ones_is_asked_for_after_a_pause():
    script = (
        SETUP
        + """
    open();
    await sample();
    const cards = [...dialog().querySelectorAll(".batch-card")];
    cards[0].querySelector('[data-right="true"]').click();
    cards[1].querySelector('[data-right="false"]').click();
    const states = (card) => [...card.querySelectorAll("button")].map((b) => b.getAttribute("aria-pressed"));
    const pressed = cards.map(states);
    const marks = cards.map((card) => card.dataset.mark);
    await waitFor(200);
    return { pressed, marks, bound: query(calls.at(-1).path),
      verdict: dialog().querySelector(".batch-verdict").textContent };
    """
    )
    found = dom_run(MODULE, script)
    assert found["pressed"] == [["true", "false"], ["false", "true"]]
    assert found["marks"] == ["right", "wrong"]
    assert found["bound"] == {"checked": "2", "wrong": "1", "total": "12"}  # the size of the batch
    assert found["verdict"] == "ui.boxbatch.bound.wrong ui.boxbatch.left_out"


@needs_node
def test_changing_a_mark_replaces_the_earlier_one_and_all_right_marks_give_the_right_verdict():
    script = (
        SETUP
        + """
    open();
    await sample([boxes[0]]);
    const card = dialog().querySelector(".batch-card");
    card.querySelector('[data-right="false"]').click();
    card.querySelector('[data-right="true"]').click();
    await waitFor(200);
    return { mark: card.dataset.mark, bound: query(calls.at(-1).path),
      verdict: dialog().querySelector(".batch-verdict").textContent };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "mark": "right",
        "bound": {"checked": "1", "wrong": "0", "total": "12"},
        "verdict": "ui.boxbatch.bound.right",
    }


@needs_node
def test_accepting_runs_the_job_shows_how_many_were_accepted_and_the_reasons_for_the_skipped_ones():
    script = (
        SETUP
        + """
    open({ scope: { task: 3, job: null } });
    document.body.querySelector("#batch-example").checked = true;
    respond = (path, init) => (init.method === "POST"
      ? { id: "j1" }
      : { id: "j1", state: "done", result: { accepted: 9, images: 4, skipped: [{ code: "x" }, { code: "x" },
        { code: "y" }] } });
    dialog().querySelector(".dialog-foot .btn-primary").click();
    await tick();
    await tick();
    await tick();
    return {
      post: calls.find((c) => c.method === "POST"), form: dialog().querySelector(".batch-form").hidden,
      lines: [...dialog().querySelectorAll(".batch-progress p")].map((p) => p.textContent),
      reasons: [...dialog().querySelectorAll(".batch-progress li")].map((li) => li.textContent),
      stillOpen: dialog() !== null, done,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["post"] == {
        "path": "/api/projects/p1/types/detection/suggestions/accept-likely",
        "method": "POST",
        "body": {"use_as_example": True, "task": 3},
    }
    assert found["form"] is True and found["stillOpen"] is True
    assert found["lines"] == ["ui.boxbatch.done", "ui.boxbatch.skipped"]
    assert found["reasons"] == ["2 × error.unknown", "1 × error.unknown"]
    assert found["done"] == []


@needs_node
def test_closing_after_something_was_accepted_tells_the_caller_and_closing_after_nothing_does_not():
    script = (
        SETUP
        + """
    const finish = async (accepted) => {
      open();
      const written = accepted > 0 ? [{ image_id: "i1", rev: 2 }] : [];
      respond = (path, init) => (init.method === "POST"
        ? { id: "j1" } : { id: "j1", state: "done", result: { accepted, images: 1, written, skipped: [] } });
      dialog().querySelector(".dialog-foot .btn-primary").click();
      await tick();
      await tick();
      await tick();
      dialog().querySelector(".dialog-foot .btn-secondary").click();
      await tick();
    };
    await finish(0);
    const none = done.length;
    await finish(3);
    return { none, after: done.length };
    """
    )
    assert dom_run(MODULE, script) == {"none": 0, "after": 1}


@needs_node
def test_a_mask_batch_sends_an_empty_request_and_a_failed_job_shows_its_reason():
    script = (
        SETUP
        + """
    open({ shaped: true });
    respond = (path, init) => (init.method === "POST"
      ? { id: "j1" } : { id: "j1", state: "failed", error_code: "unknown", error_params: {} });
    dialog().querySelector(".dialog-foot .btn-primary").click();
    await tick();
    await tick();
    await tick();
    return { body: calls.find((c) => c.method === "POST").body,
      error: dialog().querySelector(".batch-progress .notice-error")?.textContent };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {"body": {}, "error": "error.unknown"}


@needs_node
def test_a_refused_start_shows_the_error_and_leaves_the_dialog_open():
    script = (
        SETUP
        + """
    open();
    respond = () => ({ status: 409, body: { code: "unknown", params: {},
      detail: "Another job is running" } });
    dialog().querySelector(".dialog-foot .btn-primary").click();
    await tick();
    await tick();
    return { error: dialog().querySelector(".batch-progress .notice-error").textContent,
      open: dialog() !== null };
    """
    )
    assert dom_run(MODULE, script) == {"error": "Another job is running", "open": True}


@needs_node
def test_the_dialog_for_whole_images_shows_the_images_and_asks_for_no_example():
    script = (
        SETUP
        + """
    open({ whole: true, base: "/api/projects/p1/types/classification" });
    const title = dialog().querySelector(".dialog-title").textContent;
    const example = dialog().querySelector("#batch-example") !== null;
    await sample([...boxes, { ...boxes[0], id: "b3", image_id: "i2" }]);
    const pictures = [...dialog().querySelectorAll("img.batch-whole")].map((n) => n.getAttribute("src"));
    const cards = dialog().querySelectorAll(".batch-card");
    cards[0].querySelector('[data-right="true"]').click();
    cards[1].querySelector('[data-right="false"]').click();
    cards[2].querySelector('[data-right="true"]').click();
    respond = (path) => (path.includes("accept-likely")
      ? { id: "j1", state: "queued" } : { id: "j1", state: "done", result: {} });
    const foot = [...dialog().querySelectorAll(".dialog-foot .btn")];
    foot.find((b) => b.textContent === "ui.boxbatch.accept").click();
    await tick();
    await tick();
    const sent = calls.find((call) => call.path.endsWith("/suggestions/accept-likely"));
    const canvases = dialog().querySelectorAll("canvas").length;
    return { title, example, pictures, canvases, body: sent?.body };
    """
    )
    found = dom_run(MODULE, script)
    assert found["title"] == "ui.boxbatch.class.title" and found["example"] is False
    assert found["pictures"][:2] == ["/api/images/i1/thumb", "/api/images/i2/thumb"]
    assert found["canvases"] == 0
    # the image marked wrong stays to review; the one marked right on another image is sent as checked
    assert found["body"] == {"leave_out": ["i2"], "checked": [{"image_id": "i1", "id": "b1"}]}


@needs_node
def test_the_keys_mark_the_sample_and_the_others_can_be_marked_right_at_once():
    # 1 and 2 by the physical key (a French layout types & and é there)
    script = (
        WIDGET_KEYS
        + SETUP
        + """
    open();
    await sample([...boxes, { ...boxes[0], id: "b3", image_id: "i3" }]);
    const cards = [...dialog().querySelectorAll(".batch-card")];
    const key = (card, code, name) => card.dispatchEvent(keyEvent("keydown", code, name));
    key(cards[0], "Digit1", "&");
    const moved = document.activeElement === cards[1];
    key(cards[1], "Digit2", "é");
    key(cards[2], "ArrowLeft", "ArrowLeft");
    const back = document.activeElement === cards[1];
    const marks = cards.map((card) => card.dataset.mark ?? "-");
    const rest = [...dialog().querySelectorAll(".batch-sample > .btn")].at(-1);
    const before = rest.disabled;
    rest.click();
    const after = cards.map((card) => card.dataset.mark ?? "-");
    return { moved, back, marks, after, before, done: rest.disabled };
    """
    )
    found = dom_run(MODULE, script)
    assert found["moved"] is True and found["back"] is True
    assert found["marks"] == ["right", "wrong", "-"]
    assert found["after"] == ["right", "wrong", "right"]  # a wrong mark is never changed
    assert found["before"] is False and found["done"] is True  # nothing left to mark: the button is off


@needs_node
def test_a_batch_that_wrote_everything_closes_at_once_and_one_with_skipped_images_offers_undo():
    script = (
        SETUP
        + """
    const written = [{ image_id: "i1", rev: 2 }];
    open({ closeWhenDone: true });
    respond = (path, init) => (init.method === "POST"
      ? { id: "j1" } : { id: "j1", state: "done", result: { accepted: 1, images: 1, written, skipped: [] } });
    dialog().querySelector(".dialog-foot .btn-primary").click();
    await tick(); await tick(); await tick();
    const closed = dialog() === null;
    open({ closeWhenDone: true });
    const skipped = [{ code: "x" }];
    respond = (path, init) => (path.endsWith("/undo-likely") ? { undone: 1, skipped: [] }
      : init.method === "POST" ? { id: "j2" }
      : { id: "j2", state: "done", result: { accepted: 1, images: 1, written, skipped } });
    dialog().querySelector(".dialog-foot .btn-primary").click();
    await tick(); await tick(); await tick();
    const kept = dialog() !== null;
    [...dialog().querySelectorAll(".batch-progress .btn")].at(-1).click();
    await tick(); await tick();
    const undo = calls.find((c) => c.path.endsWith("/undo-likely"));
    const said = dialog().querySelector(".batch-progress p").textContent;
    dialog().querySelector(".dialog-foot .btn-secondary").click();
    await tick();
    return { closed, kept, undo, said, done };
    """
    )
    found = dom_run(MODULE, script)
    assert found["closed"] is True and found["kept"] is True
    assert found["undo"]["body"] == {"images": [{"image_id": "i1", "rev": 2}]}
    assert found["said"] == "ui.boxbatch.undone"
    assert [item["undone"] for item in found["done"]] == [False, True]


@needs_node
def test_the_accept_is_bound_to_the_runs_of_the_sample_and_a_refusal_asks_for_a_new_sample():
    script = (
        SETUP
        + """
    open();
    const drawn = boxes.map((item) => ({ ...item, run: "r1" }));
    respond = (path) => (path.includes("/suggestions/sample") ? { boxes: drawn, runs: ["r1"] } : { k: 5 });
    sampleButton().click();
    await tick();
    await tick();
    dialog().querySelectorAll(".batch-card")[0].querySelector('[data-right="true"]').click();
    respond = () => ({ status: 409, body: { code: "sample_changed", params: {}, detail: "Changed" } });
    const acceptButton = () => [...dialog().querySelectorAll(".dialog-foot .btn")].find(
      (b) => b.textContent === "ui.boxbatch.accept");
    acceptButton().click();
    await tick();
    await tick();
    const sent = calls.find((call) => call.path.endsWith("/suggestions/accept-likely"));
    return {
      body: sent.body, form: dialog().querySelector(".batch-form").hidden,
      progress: dialog().querySelector(".batch-progress").hidden,
      sample: dialog().querySelector(".batch-sample").hidden,
      verdict: dialog().querySelector(".batch-verdict").textContent,
      accept: acceptButton().hidden,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["body"] == {
        "use_as_example": False,
        "checked": [{"image_id": "i1", "id": "b1", "run": "r1"}],
        "runs": ["r1"],
    }
    assert (found["form"], found["progress"], found["sample"], found["accept"]) == (False, True, True, False)
    assert found["verdict"] in {"Changed", "error.sample_changed"}


@needs_node
def test_the_bound_says_none_is_unchecked_or_counts_when_one_in_k_reads_oddly_or_strays_from_the_count():
    script = """
    const keys = [
      [{ k: null, unchecked: 0, most: 0 }, true], [{ k: null, unchecked: 0, most: 0 }, false],
      [{ k: 4, unchecked: 26, most: 6 }, true], [{ k: 26, unchecked: 26, most: 1 }, true],
      [{ k: 1, unchecked: 26, most: 26 }, false],
      [{ k: 2, unchecked: 24, most: 9 }, false], [{ k: 40, unchecked: 5000, most: 160 }, true],
    ];
    return keys.map(([out, right]) => mod.boundKey(out, right));
    """
    assert dom_run(MODULE, script) == [
        "ui.boxbatch.bound.right_all",
        "ui.boxbatch.bound.wrong_all",
        "ui.boxbatch.bound.right",
        "ui.boxbatch.bound.right_most",
        "ui.boxbatch.bound.wrong_most",
        "ui.boxbatch.bound.wrong_most",  # 1 in 2 would say 50% where the server bounds 9 of 24
        "ui.boxbatch.bound.right_most",  # 1 in 40 would promise fewer than the 160 of the server
    ]


@needs_node
def test_accept_all_above_a_score_says_how_many_without_a_sample_and_sends_the_score():
    script = (
        SETUP
        + """
    open({ above: { score: 0.25, boxes: 7, images: 3 } });
    const form = dialog().querySelector(".batch-form");
    const shown = { title: dialog().querySelector(".dialog-title").textContent,
      texts: [...form.querySelectorAll("p")].map((p) => p.textContent).filter(Boolean),
      sample: form.querySelector(".btn") !== null,
      example: dialog().querySelector("#batch-example") !== null };
    respond = (path, init) => (init.method === "POST" ? { id: "j1" }
      : { id: "j1", state: "done", result: { accepted: 7, images: 3, written: [], skipped: [] } });
    const accept = [...dialog().querySelectorAll(".dialog-foot .btn")]
      .find((b) => b.textContent === "ui.boxbatch.accept");
    accept.click();
    const running = dialog().querySelector(".batch-progress p").textContent;
    await tick();
    await tick();
    const body = calls.find((c) => c.method === "POST").body;
    return { shown, primary: accept.classList.contains("btn-primary"), body, running };
    """
    )
    found = dom_run(MODULE, script)
    assert found["shown"] == {
        "title": "ui.boxbatch.above.title",
        "texts": ["ui.boxbatch.above.intro", "ui.likelybatch.above_note"],
        "sample": False,
        "example": False,
    }
    assert found["primary"] is True
    assert found["body"] == {"min_score": 0.25}  # never an example, never a sample
    assert found["running"] == "ui.boxbatch.above.running"  # Uncertain ones too: not "the Likely boxes"
