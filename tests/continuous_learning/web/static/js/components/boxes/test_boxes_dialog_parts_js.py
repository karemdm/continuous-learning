from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts


def test_the_dialogs_offer_pascal_voc_and_labelme_and_say_what_the_marks_and_unreadable_files_are():
    parts = read_static("js", "components", "boxes", "boxes-dialog-parts.js")
    assert 'FORMATS = ["coco", "yolo", "cvat", "voc", "labelme"]' in parts
    assert 'SHAPE_FORMATS = ["coco", "yolo", "cvat", "labelme", "masks"]' in parts
    assert "flagMarks(data.flags)" in parts and "FILE_PER_IMAGE.has(data.format)" in parts
    assert "flagMarks(labels.flags)" in read_static("js", "components", "labeled-report.js")
    export = read_static("js", "components", "export-dialog.js")
    assert 'BOX_FORMATS = ["coco", "yolo", "cvat", "voc", "labelme"]' in export
    assert 'labelme: "ui.export.format.labelme_help_shapes"' in export
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("format", "path", "placeholder", "source_help", "empty", "nothing_why"):
            assert words[f"ui.boximport.{key}.voc"] and words[f"ui.boximport.{key}.labelme"]
        assert words["ui.shapeimport.source_help.labelme"] and words["ui.boximport.flagged"]
