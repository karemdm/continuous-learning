from tests.continuous_learning.web.page_helpers import read_component, read_static

from continuous_learning.core.errors import texts


def test_the_boxes_import_blocks_only_the_polygon_dead_end_and_forgets_the_option_on_a_format_change():
    """Images alone can still be imported; only polygons left out stop the button (#825)."""
    dialog = read_component("boxes-dialog.js")
    assert "function onlyShapes(data)" in dialog and "(data.refused?.box_shape ?? 0) > 0" in dialog
    assert "data.images === 0 || onlyShapes(data)" in dialog
    assert "(current.boxes === 0 && current.complete === 0)" not in dialog
    change = dialog[dialog.index("state.format = item.format;") :][:200]
    assert "state.polygonsAsBoxes = false;" in change


def test_the_import_dialog_clears_the_path_error_when_the_format_changes():
    """The message and the red field belonged to the path of the other format (#875)."""
    dialog = read_component("boxes-dialog.js")
    paint = dialog[dialog.index("function paintFormat(s) {") :][:700]
    assert 's.error.textContent = "";' in paint and 's.path.removeAttribute("aria-invalid");' in paint


def test_the_shapes_import_counts_in_the_singular_answers_on_enter_and_shows_progress():
    """Enter in either field starts the preview, 1 mask is not plural, the apply says it started (#855)."""
    dialog = read_component("boxes-dialog.js")
    assert "for (const field of [s.path, s.images])" in dialog
    assert 't("ui.shapeimport.count_masks", { count: data.masks })' in dialog
    assert 't("ui.labeled.starting")' in dialog and 'first.element.classList.add("dialog-wide")' in dialog
    for lang in ("en", "pt"):
        words = texts(lang)
        assert words["ui.shapeimport.count_masks.one"].startswith("{count} ")
        assert words["ui.shapeimport.count_masks.one"] != words["ui.shapeimport.count_masks.other"]
        assert words["ui.labeled.starting"]


def test_the_polygon_option_of_a_yolo_import_shows_only_when_the_folder_has_polygons():
    """A folder of plain boxes gets no polygon option; the classes of a run are listed by count (#861)."""
    dialog = read_component("boxes-dialog.js")
    assert "polygonsField.hidden = !(data.polygons > 0)" in dialog
    panel = read_static("js", "components", "train-panel.js")
    assert "perClass[b.id] - perClass[a.id]" in panel
