from tests.continuous_learning.web.page_helpers import read_labeled_dialog, read_static


def test_a_project_without_segmentation_is_not_asked_about_masks_when_it_imports_or_exports():
    """Classification alone has no mask option in the labeled import or the class folders export (#885)."""
    labeled = read_labeled_dialog()
    assert "detectMasks: offersMasks(project) && " in labeled
    assert 'masksRow.hidden = state.kind !== "folder" || !offersMasks(project);' in labeled
    assert "const masksRow2 = offersMasks(s.project) ?" in labeled
    export = read_static("js", "components", "export-dialog.js")
    assert "hidden: boxes || !offersMasks(project)" in export
    assert "masks: !boxes && offersMasks(project) && s.masks.checked" in export
