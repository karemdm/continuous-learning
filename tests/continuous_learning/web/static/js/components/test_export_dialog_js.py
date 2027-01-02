# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "export-dialog.js")

SETUP = """
const asked = [];
let answer = null;
let videos = [];
const waiting = [];
globalThis.fetch = (url, init) => {
  asked.push([init?.method ?? "GET", String(url), init?.body ? JSON.parse(init.body) : null]);
  const reply = { ok: true, status: 200, headers: new Headers(), json: async () => (String(url).endsWith("/videos") ? { videos } : (answer ?? { id: "job1" })) };
  return String(url).endsWith("/labels/summary") ? new Promise((done) => waiting.push(() => done(reply))) : Promise.resolve(reply);
};
const open = (type, extra = {}) => mod.openExportDialog({ project: { id: "p1", name: "P", type }, onStarted() {}, ...extra });
const dialog = () => document.querySelector("dialog");
"""


@needs_node
def test_the_export_dialog_of_boxes_says_how_many_labeled_images_are_in_each_state():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const returned = open("detection");
        const states = dialog().querySelector(".export-states");
        const before = { hidden: states.hidden, asked: asked.map(([, url]) => url) };
        answer = { total_images: 9, labeled: 6, status: { in_progress: 1, complete: 4, no_object: 1 } };
        waiting.forEach((done) => done());
        await tick();
        return { returned: returned === undefined, before, after: [states.hidden, states.textContent] };
        """,
    )
    # the dialog opens at once and the counts arrive after it
    assert shown["returned"] is True
    assert shown["before"] == {
        "hidden": True,
        "asked": ["/api/projects/p1/types/detection/labels/summary", "/api/projects/p1/videos"],
    }
    assert shown["after"] == [False, "ui.export.states"]
    for lang in ("en", "pt"):
        text = texts(lang)["ui.export.states"]
        assert "{progress}" in text and "{complete}" in text and "{none}" in text


@needs_node
def test_the_export_dialog_leaves_out_what_is_empty_once_the_counts_arrive():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const read = async (reference) => {
          document.dispatchEvent(new CustomEvent("cl:queue"));  // the API forgets the summary it kept
          open("detection");
          answer = { total_images: 3, labeled: 3, status: { in_progress: 0, complete: 2, no_object: 1 }, reference: { total: reference } };
          waiting.splice(0).forEach((done) => done());
          await tick();
          const found = [...document.querySelectorAll("dialog")].pop();
          return [found.querySelector(".export-states").textContent, found.querySelector('label[for="export-reference"]').hidden];
        };
        return [await read(0), await read(2)];
        """,
    )
    assert shown == [["ui.export.states_done", True], ["ui.export.states_done", False]]
    for lang in ("en", "pt"):
        text = texts(lang)["ui.export.states_done"]
        assert "{complete}" in text and "{none}" in text and "{progress}" not in text


@needs_node
def test_the_export_of_classes_counts_the_images_kept_to_measure_it_leaves_out():
    shown = dom_run(
        MODULE,
        """
        const summary = { total_images: 19, reference: { total: 7 } };
        return [mod.leftOut(summary, false, false), mod.leftOut(summary, false, true), mod.leftOut(summary, true, false), mod.leftOut({ total_images: 3 }, false, false)];
        """,
    )
    assert shown == [7, 0, 0, 0]


@needs_node
def test_the_export_of_classes_asks_for_the_layout_once_by_its_title_and_a_link():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        open("classification", { layout: "csv" });
        const title = () => dialog().querySelector(".dialog-title").textContent;
        const first = title();
        const radios = dialog().querySelectorAll('input[name="layout"]').length;
        const switcher = dialog().querySelector(".segmented");
        const hiddenAtFirst = switcher.hidden;
        dialog().setAttribute("open", "");  // the stub does not set the attribute the title is found by
        dialog().querySelector(".export-other").click();
        switcher.querySelector('[data-format="folders"]').click();
        return { first, radios, hiddenAtFirst, shown: switcher.hidden, second: title() };
        """,
    )
    assert shown == {
        "first": "ui.export.title.csv",
        "radios": 0,
        "hiddenAtFirst": True,
        "shown": False,
        "second": "ui.export.title.folders",
    }


@needs_node
def test_the_export_dialog_opens_at_once_and_speaks_plainly():
    """The counts arrive after the dialog opened; no ImageFolder, no unrelated example path."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        open("classification");
        const hint = dialog().querySelector('label[for="export-scope-selected"] .export-hint').textContent;
        const lines = dialog().querySelectorAll("p.muted").map((line) => line.textContent);
        const browse = dialog().querySelector("#export-folder-picker-browse");
        browse.click();
        const newFolder = document.querySelector("#export-folder-picker-new").hidden;
        return { open: dialog() !== null, hint, plain: lines.includes("ui.export.never_plain"), browse: browse?.textContent, newFolder };
        """,
    )
    assert shown == {
        "open": True,
        "hint": "ui.export.selected_none",
        "plain": True,
        "browse": "ui.browse.button",
        "newFolder": False,  # an export folder can be made where it is chosen
    }
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("ui.export.menu.folders", "ui.export.layout.folders", "ui.export.menu.csv"):
            assert "ImageFolder" not in words[key], key
        for system in ("windows", "mac", "linux"):  # one short path: it fits the field of a phone
            example = words[f"ui.export.folder.placeholder.{system}"]
            assert " " not in example and len(example) <= 26, example
        assert (
            "class_name" not in words["ui.export.never_plain"]
            and "labels.csv" in words["ui.export.never_plain"]
        )


@needs_node
def test_the_export_dialog_of_polygons_and_masks_chooses_the_output_and_offers_its_formats():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        open("segmentation", { layout: "coco" });
        const offered = () => dialog().querySelectorAll(".segmented button").filter((button) => !button.hidden).map((button) => button.dataset.format);
        const instance = offered();
        const semantic = dialog().querySelector("#export-output-semantic");
        const off = [semantic.disabled, dialog().querySelector("#export-output-instance").disabled];
        const reason = dialog().querySelector('label[for="export-output-semantic"] .export-hint').textContent;
        dialog().querySelector('.segmented button[data-format="masks"]').click();
        const on = semantic.disabled;
        semantic.checked = true;
        semantic.dispatchEvent(new Event("change"));
        const after = offered();
        dialog().querySelector("#export-folder").value = "C:/out";
        dialog().querySelector(".dialog-foot .btn-primary").click();
        await tick();
        const sent = asked.find(([method]) => method === "POST")[2];
        return {
          formats: mod.OUTPUT_FORMATS, instance, after, off, on, reason, sent: [sent.output, sent.format],
          start: [mod.startOutput("coco", "semantic"), mod.startOutput("mask_classes", "instance"), mod.startOutput("masks", "semantic")],
        };
        """,
    )
    assert shown["formats"] == {
        "instance": ["coco", "yolo", "cvat", "labelme", "masks"],
        "semantic": ["masks", "mask_classes"],
    }
    assert shown["instance"] == ["coco", "yolo", "cvat", "labelme", "masks"]
    assert shown["after"] == ["masks", "mask_classes"]
    # an output the format cannot write is off, with the reason; the format never changes by itself
    assert shown["off"] == [True, False] and shown["on"] is False
    assert shown["reason"] == "ui.export.output.other_format"
    assert shown["sent"] == ["semantic", "masks"]
    assert shown["start"] == ["instance", "semantic", "semantic"]
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("title", "instance", "instance_hint", "semantic", "semantic_hint", "other_format"):
            assert words[f"ui.export.output.{key}"]
        assert words["error.export_output_format"]


@needs_node
def test_a_refusal_not_about_the_folder_shows_at_the_foot_and_leaves_the_folder_valid():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        open("detection");
        const refusal = { ok: false, status: 422, headers: new Headers(), json: async () => ({ code: "nothing_to_export", detail: "none" }) };
        globalThis.fetch = async () => refusal;
        const folder = dialog().querySelector("#export-folder");
        folder.value = "D:/out";
        dialog().querySelector(".dialog-foot .btn-primary").click();
        for (let i = 0; i < 6; i += 1) { await tick(); }
        const errors = dialog().querySelectorAll(".field-error").map((line) => line.textContent).filter(Boolean);
        return [errors, folder.getAttribute("aria-invalid"), dialog().querySelector(".form").lastChild.textContent];
        """,
    )
    assert shown == [["none"], None, "none"]


@needs_node
def test_the_export_dialog_of_boxes_offers_mot_and_cvat_video_only_when_the_project_has_videos():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const last = () => [...document.querySelectorAll("dialog")].pop();
        const offered = () => last().querySelectorAll(".segmented button").filter((button) => !button.hidden).map((button) => button.dataset.format);
        open("detection");
        await tick();
        const without = offered();
        videos = [{ id: "v1", name: "a.mp4", frames: 1, fps: 25 }, { id: "v2", name: "b.mp4", frames: 40, fps: 25 }];
        open("detection");
        await tick();
        const all = offered();
        const field = last().querySelector("#export-video");
        const options = field.children.map((option) => [option.value, option.textContent]);
        const before = [last().querySelector(".export-hint") !== null, field.parentNode.hidden];
        last().querySelector('.segmented button[data-format="mot"]').click();
        const shownNow = [field.parentNode.hidden, last().querySelector('label[for="export-scope-all"]').parentNode.parentNode.hidden];
        field.value = "v2";
        last().querySelector("#export-folder").value = "C:/out";
        last().querySelector(".dialog-foot .btn-primary").click();
        await tick();
        const sent = asked.find(([method]) => method === "POST")[2];
        open("detection", { layout: "cvat_video" });  // the item of the Export menu
        await tick();
        const fromMenu = [last().querySelector('.segmented button[aria-pressed="true"]')?.dataset.format, last().querySelector("#export-video").parentNode.hidden];
        return { without, offered: all, options, before, shownNow, sent: [sent.format, sent.video, sent.reference], fromMenu };
        """,
    )
    assert shown["without"] == ["coco", "yolo", "cvat", "voc", "labelme"]
    assert shown["offered"] == ["coco", "yolo", "cvat", "voc", "labelme", "mot", "cvat_video"]
    assert shown["options"] == [["v1", "ui.export.video.option"], ["v2", "ui.export.video.option"]]
    assert shown["before"][1] is True and shown["shownNow"] == [False, True]
    assert shown["sent"] == ["mot", "v2", None]
    assert shown["fromMenu"] == ["cvat_video", False]
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("mot_help", "mot_line", "cvat_video_help", "cvat_video_line"):
            assert words[f"ui.export.format.{key}"]
        assert words["ui.export.video.option.one"] != words["ui.export.video.option.other"] or lang == "pt"
