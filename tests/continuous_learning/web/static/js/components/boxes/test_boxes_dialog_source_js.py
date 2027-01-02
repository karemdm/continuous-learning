# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "boxes-dialog-source.js")

SETUP = """
const calls = [];
globalThis.fetch = async (url, init) => {
  calls.push({ url, method: init.method, body: JSON.parse(init.body ?? "null") });
  return { ok: true, status: 200, json: async () => PREVIEW, headers: new Headers() };
};
const PROJECT = { id: "p1", name: "Cats", type: "detection", classes: [] };
const dialog = () => document.body.querySelector("dialog");
const change = (node) => node.dispatchEvent(new Event("change", { bubbles: true }));
const PREVIEW = {
  images: 2, with_boxes: 1, without_boxes: 1, boxes: 3, groups: [], sets: [], polygons: 0,
  missing: [], missing_count: 0, ambiguous: [], ambiguous_count: 0, unreadable: [], unreadable_count: 0,
  orphans: 0, format: "coco", prefix: null, refused: {}, complete: 0, unlisted: 0, flags: {}, clipped: 0,
  names_file: null, shapes: 0,
};
"""


@needs_node
def test_the_first_dialog_asks_for_the_format_and_the_path_with_a_preview_button():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.openSource("boxes", PROJECT, () => 1, null, []);
        const d = dialog();
        return {
          title: d.querySelector(".dialog-title").textContent,
          wide: d.classList.contains("dialog-wide"),
          buttons: d.querySelectorAll(".dialog-foot button").map((b) => b.textContent),
          radios: d.querySelectorAll("input[type=radio]").map((r) => [r.getAttribute("value"), r.checked]),
          label: d.querySelector("label[for=boxes-path]").textContent,
          focused: document.activeElement.id,
        };
        """,
    )
    assert shown["title"] == "ui.boximport.title"
    assert shown["wide"] is True
    assert shown["buttons"] == ["ui.close", "ui.labeled.preview"]
    assert shown["radios"] == [
        ["coco", True],
        ["yolo", False],
        ["cvat", False],
        ["voc", False],
        ["labelme", False],
        ["tracks", False],
    ]
    assert shown["label"] == "ui.boximport.path.coco"
    assert shown["focused"] == "boxes-path"


@needs_node
def test_the_shapes_dialog_offers_the_formats_of_polygons_and_masks():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.openSource("shapes", PROJECT, () => 1, null, []);
        const d = dialog();
        return {
          title: d.querySelector(".dialog-title").textContent,
          formats: d.querySelectorAll("input[type=radio]").map((r) => r.getAttribute("value")),
        };
        """,
    )
    assert shown["title"] == "ui.shapeimport.title"
    assert shown["formats"] == ["coco", "yolo", "cvat", "labelme", "masks"]


@needs_node
def test_the_browse_list_chooses_the_kind_of_path_each_format_reads():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const urls = [];
        globalThis.fetch = async (url) => {
          urls.push(String(url));
          const listing = { path: "/x", parent: null, home: "/h", drives: [], truncated: false, entries: [] };
          return { ok: true, status: 200, headers: new Headers(), json: async () => listing };
        };
        mod.openSource("boxes", PROJECT, () => 1, null, []);
        const d = dialog();
        const typedFor = [["coco", "/data/a.json"], ["cvat", "/data/a.xml"], ["yolo", "/data"]];
        for (const [format, typed] of typedFor) {
          const radio = d.querySelector(`#boxes-format-${format}`);
          radio.checked = true;
          change(radio);
          await tick();
          d.querySelector("#boxes-path").value = typed;
          d.querySelector("#boxes-picker-browse").click();
          await tick();
        }
        return urls.filter((url) => !url.includes("places"));
        """,
    )
    assert shown == [
        "/api/browse?path=%2Fdata&drives=false&files=json",
        "/api/browse?path=%2Fdata&drives=false&files=xml",
        "/api/browse?path=%2Fdata&drives=false",
    ]


@needs_node
def test_choosing_another_format_changes_the_texts_and_keeps_the_path_typed_for_the_old_one():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.openSource("boxes", PROJECT, () => 1, null, []);
        const d = dialog();
        const path = d.querySelector("#boxes-path");
        const folder = d.querySelector("#boxes-images").closest(".field");
        const before = folder.hidden;
        path.value = "  /data/annotations.json  ";
        const yolo = d.querySelector("#boxes-format-yolo");
        yolo.checked = true;
        change(yolo);
        const saved = localStorage.getItem("cl.boxes_coco:p1");
        const afterYolo = {
          label: d.querySelector("label[for=boxes-path]").textContent,
          placeholder: path.getAttribute("placeholder"),
          path: path.value,
          hidden: folder.hidden,
        };
        const coco = d.querySelector("#boxes-format-coco");
        coco.checked = true;
        change(coco);
        return { before, saved, afterYolo, back: path.value, shownAgain: folder.hidden };
        """,
    )
    assert shown["before"] is False
    assert shown["saved"] == "/data/annotations.json"
    assert shown["afterYolo"] == {
        "label": "ui.boximport.path.yolo",
        "placeholder": "ui.boximport.placeholder.yolo",
        "path": "/data/annotations.json",  # nothing kept for YOLO: the path just typed stays
        "hidden": True,
    }
    assert shown["back"] == "/data/annotations.json"
    assert shown["shownAgain"] is False


@needs_node
def test_a_preview_without_a_path_says_so_and_sends_nothing():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.openSource("boxes", PROJECT, () => 1, null, []);
        const d = dialog();
        d.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        const path = d.querySelector("#boxes-path");
        return {
          error: d.querySelector("#boxes-error").textContent,
          invalid: path.getAttribute("aria-invalid"),
          calls: calls.length,
          open: d.isConnected,
        };
        """,
    )
    assert shown == {
        "error": "ui.boximport.empty.coco",
        "invalid": "true",
        "calls": 0,
        "open": True,
    }


@needs_node
def test_a_preview_posts_the_source_remembers_it_and_opens_the_second_dialog():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.openSource("boxes", PROJECT, () => 1, null, []);
        const first = dialog();
        first.querySelector("#boxes-path").value = " /data/coco.json ";
        first.querySelector("#boxes-images").value = " /data/images ";
        first.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        await tick();
        const second = dialog();
        return {
          call: calls[0],
          remembered: [
            localStorage.getItem("cl.boxes_coco:p1"),
            localStorage.getItem("cl.boxes_format"),
            localStorage.getItem("cl.boxes_images_folder:p1"),
          ],
          second: second.querySelector(".dialog-title").textContent,
          sameDialog: second === first,
        };
        """,
    )
    assert shown["call"]["url"] == "/api/projects/p1/labeled-import/boxes/preview"
    assert shown["call"]["method"] == "POST"
    assert shown["call"]["body"] == {
        "path": "/data/coco.json",
        "format": "coco",
        "strip_prefix": False,
        "confirmed": False,
        "type": "detection",
        "images_folder": "/data/images",
    }
    assert shown["remembered"] == ["/data/coco.json", "coco", "/data/images"]
    assert shown["second"] == "ui.boximport.preview_title"
    assert shown["sameDialog"] is False


@needs_node
def test_the_paths_typed_in_one_project_are_not_offered_in_another():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        localStorage.setItem("cl.boxes_coco:p1", "/data/cars.json");
        localStorage.setItem("cl.boxes_images_folder:p1", "/data/cars");
        const fields = () => ["#boxes-path", "#boxes-images"].map((id) => dialog().querySelector(id).value);
        mod.openSource("boxes", { ...PROJECT, id: "p2" }, () => 1, null, []);
        const other = fields();
        document.querySelectorAll("dialog").forEach((item) => item.remove());
        mod.openSource("boxes", PROJECT, () => 1, null, []);
        return [other, fields()];
        """,
    )
    assert shown == [["", ""], ["/data/cars.json", "/data/cars"]]


@needs_node
def test_the_tracks_format_asks_for_a_path_only_and_previews_on_its_own_endpoint():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        globalThis.fetch = async (url, init) => {
          calls.push({ url, body: JSON.parse(init.body) });
          const video = { id: "v1", name: "street.mp4", frames: 30 };
          const data = { format: "cvat", video, tracks: 1, boxes: 2, held: 0, refused: {}, replaced: 0, names: [] };
          return { ok: true, status: 200, headers: new Headers(), json: async () => data };
        };
        mod.openSource("boxes", PROJECT, () => 1, null, [], () => 1);
        const first = dialog();
        const radio = first.querySelector("#boxes-format-tracks");
        radio.checked = true;
        change(radio);
        const hidden = first.querySelector("#boxes-images").closest(".field").hidden;
        const label = first.querySelector("label[for=boxes-path]").textContent;
        first.querySelector("#boxes-path").value = " /clips/annotations.xml ";
        first.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        await tick();
        return { hidden, label, calls, second: dialog().querySelector(".dialog-title").textContent, saved: localStorage.getItem("cl.boxes_format") };
        """,
    )
    assert shown["hidden"] is True
    assert shown["label"] == "ui.tracksimport.path"
    assert shown["calls"] == [
        {
            "url": "/api/projects/p1/labeled-import/tracks/preview",
            "body": {"path": "/clips/annotations.xml", "confirmed": False, "type": "detection"},
        }
    ]
    assert shown["second"] == "ui.tracksimport.preview_title"
    assert shown["saved"] == "tracks"


@needs_node
def test_a_path_kept_for_the_new_format_wins_over_the_one_just_typed():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        localStorage.setItem("cl.boxes_yolo:p1", "/data/yolo");
        mod.openSource("boxes", PROJECT, () => 1, null, []);
        const d = dialog();
        const path = d.querySelector("#boxes-path");
        path.value = "/data/annotations.json";
        const yolo = d.querySelector("#boxes-format-yolo");
        yolo.checked = true;
        change(yolo);
        return path.value;
        """,
    )
    assert shown == "/data/yolo"
