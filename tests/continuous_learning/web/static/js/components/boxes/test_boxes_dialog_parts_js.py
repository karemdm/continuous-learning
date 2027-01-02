# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "boxes", "boxes-dialog-parts.js")


@needs_node
def test_the_dialogs_offer_pascal_voc_and_labelme_and_name_the_texts_of_each():
    shown = dom_run(
        MODULE,
        """
        const keys = ["format", "path", "placeholder", "source_help", "empty", "nothing_why"];
        return {
          boxes: mod.FORMATS,
          shapes: mod.SHAPE_FORMATS,
          texts: ["voc", "labelme"].flatMap((format) => keys.map((key) => mod.textKey("boxes", `${key}.${format}`))),
          shapeHelp: mod.textKey("shapes", "source_help.labelme"),
        };
        """,
    )
    assert shown["boxes"] == ["coco", "yolo", "cvat", "voc", "labelme"]
    assert shown["shapes"] == ["coco", "yolo", "cvat", "labelme", "masks"]
    assert shown["shapeHelp"] == "ui.shapeimport.source_help.labelme"
    for lang in ("en", "pt"):
        words = texts(lang)
        assert all(words.get(key) for key in shown["texts"]), lang
        assert words[shown["shapeHelp"]] and words["ui.boximport.flagged"]


@needs_node
def test_the_flags_of_the_marks_are_counted_and_the_unreadable_files_are_named_for_the_format():
    shown = dom_run(
        MODULE,
        """
        const unreadable = (format) => mod.unreadableList({ format, unreadable_count: 1, unreadable: ["x"] })[0].textContent;
        return {
          marks: mod.flagMarks({ difficult: 2, occluded: 0, other: 5 }),
          none: mod.flagMarks(undefined),
          voc: unreadable("voc"),
          labelme: unreadable("labelme"),
          yolo: unreadable("yolo"),
        };
        """,
    )
    assert shown["marks"] == "ui.boximport.flag_mark.difficult"
    assert shown["none"] == ""
    assert shown["voc"] == shown["labelme"] == "ui.boximport.unreadable_files_note"
    assert shown["yolo"] == "ui.boximport.unreadable_note"


@needs_node
def test_a_yolo_folder_with_only_polygons_is_first_read_with_the_polygons_turned_into_boxes():
    shown = dom_run(
        MODULE,
        """
        const bodies = [];
        globalThis.fetch = async (url, init) => {
          const body = JSON.parse(init.body);
          bodies.push(Boolean(body.polygons_as_boxes));
          const data = body.polygons_as_boxes ? { boxes: 30, complete: 8, refused: {} } : { boxes: 0, complete: 0, refused: { box_shape: 30 } };
          return { ok: true, status: 200, json: async () => data, headers: new Headers() };
        };
        const yolo = await mod.readFirstPreview("p1", { kind: "boxes", format: "yolo", path: "x", type: "detection" });
        const coco = await mod.readFirstPreview("p1", { kind: "boxes", format: "coco", path: "x", type: "detection" });
        return [yolo.state.polygonsAsBoxes, yolo.data.boxes, coco.state.polygonsAsBoxes ?? false, bodies];
        """,
    )
    assert shown == [True, 30, False, [False, True, False]]


@needs_node
def test_the_background_images_of_a_yolo_folder_get_a_note_only_when_there_are_some():
    shown = dom_run(
        MODULE,
        """
        const base = { kind: "boxes", format: "yolo", refused: {}, complete: 0, images: 4, unlisted: 0, flags: {}, clipped: 0, names_file: "classes.txt" };
        const texts = (data) => mod.notes(data, true).map((note) => note.textContent);
        return { some: texts({ ...base, background: 2 }), none: texts({ ...base, background: 0 }) };
        """,
    )
    assert "ui.boximport.background" in shown["some"]
    assert "ui.boximport.background" not in shown["none"]
    for lang in ("en", "pt"):
        assert texts(lang)["ui.boximport.background.other"], lang


@needs_node
def test_a_box_refused_for_its_track_has_a_reason_of_its_own():
    shown = dom_run(MODULE, 'return [mod.reasonText("box_track_invalid", 2), mod.reasonText("other", 1)];')
    assert shown == ["ui.boximport.reason.box_track_invalid", "ui.boximport.reason.box_invalid"]
