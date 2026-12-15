from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts


def test_the_export_dialog_of_boxes_says_how_many_labeled_images_are_in_each_state():
    dialog = read_static("js", "components", "export-dialog.js")
    assert "hidden: !counts?.status" in dialog and "ui.export.states" in dialog
    for lang in ("en", "pt"):
        text = texts(lang)["ui.export.states"]
        assert "{progress}" in text and "{complete}" in text and "{none}" in text


def test_the_export_dialog_opens_at_once_and_speaks_plainly():
    """Issue #1202: the counts arrive after the dialog opened; no ImageFolder, no unrelated example path."""
    dialog = read_static("js", "components", "export-dialog.js")
    assert (
        "export function openExportDialog(" in dialog
        and "export async function openExportDialog(" not in dialog
    )
    assert dialog.index("const dialog = openDialog(") < dialog.index("/labels/summary")
    assert 't("ui.export.selected_none")' in dialog and 't("ui.export.never_plain")' in dialog
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("ui.export.menu.folders", "ui.export.layout.folders", "ui.export.menu.csv"):
            assert "ImageFolder" not in words[key], key
        assert "tiles" not in words["ui.export.folder.placeholder"]
        assert (
            "class_name" not in words["ui.export.never_plain"]
            and "labels.csv" in words["ui.export.never_plain"]
        )


def test_the_export_dialog_of_polygons_and_masks_chooses_the_output_and_offers_its_formats():
    dialog = read_static("js", "components", "export-dialog.js")
    assert 'instance: ["coco", "yolo", "cvat", "labelme", "masks"]' in dialog
    assert 'semantic: ["masks", "mask_classes"]' in dialog
    assert "export function startOutput(" in dialog and "output: chosen.output" in dialog
    assert "button.hidden = s.shapes && !OUTPUT_FORMATS[chosen.output]" in dialog
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("title", "instance", "instance_hint", "semantic", "semantic_hint"):
            assert words[f"ui.export.output.{key}"]
        assert words["error.export_output_format"]
