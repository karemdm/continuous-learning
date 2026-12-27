from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.data.importing.reference_split import KEEP_TO_MEASURE, examples_of

MODULE = ("components", "boxes", "boxes-dialog-preview.js")

SETUP = """
const calls = [];
let answer = { status: 200, body: { id: "job1" } };
globalThis.fetch = async (url, init) => {
  calls.push({ url, body: JSON.parse(init.body ?? "null") });
  return {
    ok: answer.status === 200,
    status: answer.status,
    json: async () => answer.body,
    headers: new Headers(),
  };
};
const PROJECT = { id: "p1", name: "Cats", classes: [{ id: "c1", name: "cat", color: "#ff0000" }] };
const STATE = {
  kind: "boxes", type: "detection", format: "coco", path: "/a.json",
  imagesFolder: "", stripPrefix: false, polygonsAsBoxes: false,
};
const FOUND = {
  images: 2, with_boxes: 1, without_boxes: 1, boxes: 3, polygons: 0, sets: [], format: "coco",
  groups: [
    { name: "cat", label: "cat", images: 2, boxes: 2, known: true,
      suggestion: { action: "existing", class_id: "c1", name: null } },
    { name: "dog", label: "dog", images: 1, boxes: 1, known: true,
      suggestion: { action: "ignore", class_id: null, name: null } },
  ],
  missing: ["lost.jpg"], missing_count: 1, ambiguous: [], ambiguous_count: 0, unreadable: [],
  unreadable_count: 0, orphans: 0, prefix: null, refused: {}, complete: 0, unlisted: 0, flags: {},
  clipped: 0, names_file: null,
};
const started = [];
const open = (found = FOUND, state = STATE) => {
  mod.openPreview(PROJECT, { ...state }, found, (job) => started.push(job), []);
  return document.body.querySelector("dialog");
};
const applyOf = (d) => d.querySelector(".dialog-foot .btn-primary");
"""


@needs_node
def test_the_preview_dialog_shows_the_found_boxes_the_missing_images_and_two_buttons():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const d = open();
        const rows = d.querySelectorAll(".dialog-foot button");
        return {
          title: d.querySelector(".dialog-title").textContent,
          wide: d.classList.contains("dialog-wide"),
          buttons: rows.map((b) => b.textContent),
          facts: d.querySelector(".labeled-facts").textContent,
          missing: d.querySelector(".refused-name").textContent,
          applyOff: applyOf(d).disabled,
          prefix: d.querySelector(".notice-info").hidden,
          listed: d.querySelector(".boxes-notes").textContent,
        };
        """,
    )
    assert shown["title"] == "ui.boximport.preview_title"
    assert shown["wide"] is True
    assert shown["buttons"] == ["ui.labeled.back", "ui.labeled.apply"]
    # one of the two images has no box
    assert shown["facts"] == "ui.boximport.facts ui.boximport.facts_without"
    assert shown["missing"] == "lost.jpg"
    assert shown["applyOff"] is False
    assert shown["prefix"] is True
    assert shown["listed"] == ""


@needs_node
def test_a_source_with_no_image_explains_why_and_refuses_to_apply():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const d = open({ ...FOUND, images: 0, boxes: 0, groups: [], missing: [], missing_count: 0 });
        const applyOff = applyOf(d).disabled;
        applyOf(d).click();
        await tick();
        return {
          applyOff,
          why: d.querySelector(".boxes-notes").textContent,
          hidden: [".labeled-summary", ".labeled-listed", "details.advanced"].map(
            (selector) => d.querySelector(selector).hidden,
          ),
          failure: d.querySelectorAll("p[role=alert]").at(-1).textContent,
          calls: calls.length,
          still: d.isConnected,
        };
        """,
    )
    assert shown == {
        "applyOff": True,
        "why": "ui.boximport.nothing_why.coco",
        "hidden": [True, True, True],
        "failure": "ui.boximport.nothing",
        "calls": 0,
        "still": True,
    }


@needs_node
def test_apply_posts_the_choices_and_the_options_and_hands_the_job_over_after_closing():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const d = open();
        const replace = d.querySelector("#boxes-conflicts-replace");
        replace.checked = true;
        replace.dispatchEvent(new Event("change", { bubbles: true }));
        applyOf(d).click();
        await tick();
        await tick();
        return { call: calls[0], started, open: d.isConnected };
        """,
    )
    call = shown["call"]
    assert call["url"] == "/api/projects/p1/labeled-import/boxes"
    body = call["body"]
    assert body["path"] == "/a.json"
    assert body["format"] == "coco"
    assert body["choices"] == [
        {"name": "cat", "action": "existing", "class_id": "c1"},
        {"name": "dog", "action": "ignore"},
    ]
    assert body["conflicts"] == "replace"
    assert body["all_listed"] is True
    assert shown["started"] == [{"id": "job1"}]
    assert shown["open"] is False


@needs_node
def test_a_refusal_of_the_server_is_written_in_the_dialog_which_stays_open():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        answer = { status: 409, body: { code: "unreadable_source", detail: "The folder is gone" } };
        const d = open();
        applyOf(d).click();
        await tick();
        await tick();
        return {
          failure: d.querySelectorAll("p[role=alert]").at(-1).textContent,
          label: applyOf(d).textContent,
          open: d.isConnected,
          started: started.length,
        };
        """,
    )
    assert shown == {
        "failure": "The folder is gone",
        "label": "ui.labeled.apply",
        "open": True,
        "started": 0,
    }


@needs_node
def test_saying_that_the_files_do_not_list_every_object_changes_the_note():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const d = open({ ...FOUND, complete: 4 });
        const before = d.querySelector(".boxes-notes").textContent;
        const listed = d.querySelector("#boxes-all-listed");
        listed.checked = false;
        listed.dispatchEvent(new Event("change", { bubbles: true }));
        return { before, after: d.querySelector(".boxes-notes").textContent };
        """,
    )
    assert shown == {"before": "ui.boximport.complete", "after": "ui.boximport.unmarked"}


@needs_node
def test_the_polygon_option_of_a_yolo_folder_reads_the_preview_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const yolo = { ...STATE, format: "yolo" };
        const d = open({ ...FOUND, format: "yolo", polygons: 2, names_file: "classes.txt" }, yolo);
        const field = d.querySelector("#boxes-polygons").closest(".labeled-listed");
        const visible = !field.hidden;
        answer = { status: 200, body: { ...FOUND, format: "yolo", polygons: 2, names_file: "classes.txt" } };
        const box = d.querySelector("#boxes-polygons");
        box.checked = true;
        box.dispatchEvent(new Event("change", { bubbles: true }));
        await tick();
        await tick();
        return { visible, call: calls[0] };
        """,
    )
    assert shown["visible"] is True
    assert shown["call"]["url"] == "/api/projects/p1/labeled-import/boxes/preview"
    assert shown["call"]["body"]["polygons_as_boxes"] is True


@needs_node
def test_back_reopens_the_first_dialog_with_the_source_and_without_the_prefix_strip():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const d = open();
        d.querySelector(".dialog-foot-start").click();
        await tick();
        await tick();
        const first = document.body.querySelector("dialog");
        return {
          title: first.querySelector(".dialog-title").textContent,
          reopened: first !== d,
          format: first.querySelector("#boxes-format-coco").checked,
        };
        """,
    )
    assert shown == {"title": "ui.boximport.title", "reopened": True, "format": True}


@needs_node
def test_the_purpose_counts_keep_the_margin_to_measure_of_the_apply():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const cat = { ...FOUND.groups[0], images: 20 };
        const d = open({ ...FOUND, images: 20, groups: [cat], sets: [{ names: ["cat"], images: 20 }] });
        const cells = (row) => row.querySelectorAll(".map-num").map((c) => c.textContent);
        return d.querySelectorAll(".purpose-table tbody tr").map(cells);
        """,
    )
    taught = examples_of(20, 10, KEEP_TO_MEASURE)
    assert shown == [[str(taught), str(20 - taught)]] and taught < 10
