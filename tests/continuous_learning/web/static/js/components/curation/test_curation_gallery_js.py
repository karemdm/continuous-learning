from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_the_gallery_steps_to_the_previous_and_next_group_and_stops_at_either_end():
    # [ and ] go to the previous and next cluster or region
    code = "[stepGroup([0, 1, 2], 1, -1), stepGroup([0, 1, 2], 1, 1), stepGroup([0, 1, 2], 0, -1), "
    code += 'stepGroup(["r1", "r2"], "r2", 1), stepGroup([0, 1], 5, 1)]'
    module = ("components", "curation", "curation-gallery.js")
    assert node_json(module, "stepGroup", code) == [0, 2, None, None, None]


def test_the_gallery_opens_with_the_whole_group_ticked_and_its_bar_acts_on_the_ticked_images():
    # the bar said "Label 8" with no image ticked, and Space dropped the selection to one image
    gallery = read_static("js", "components", "curation", "curation-gallery.js")
    assert "g.grid.selectAll(s.ids);" in gallery and "ids: () => g.grid.selectedIds()," in gallery
    assert "galleryIds" not in gallery
    grid = read_static("js", "components", "image-grid.js")
    assert "selectAll: (ids) => selectEverything(s, ids)," in grid
    keys = read_static("js", "components", "grid", "grid-keys.js")
    assert "function selectEverything(s, ids = loadedImages(s).map((image) => image.id)) {" in keys
