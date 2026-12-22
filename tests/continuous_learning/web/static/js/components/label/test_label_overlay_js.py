from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_the_image_viewer_draws_the_label_of_every_type_behind_a_show_labels_check():
    kinds, held = node_json(
        ("components", "label", "label-overlay.js"),
        "overlayKind, heldBack",
        '[["classification", "anomaly", "detection", "segmentation"].map(overlayKind),'
        " [heldBack({reference: {seen: false}}), heldBack({reference: {seen: true}}), heldBack({})]]",
    )
    assert kinds == ["class", "class", "boxes", "shapes"] and held == [True, False, False]
    box = node_json(
        ("components", "shapes", "shape-overlay.js"),
        "boxRect",
        "boxRect([0.1, 0.2, 0.5, 0.25], {width: 800, height: 400})",
    )
    assert box == {"x": 80, "y": 80, "width": 400, "height": 100}
    overlay = read_static("js", "components", "label", "label-overlay.js")
    assert "drawBox(context, layer.shape, layer.item.color, size);" in overlay
    assert "classChip(item)" in overlay and "classSwatch(item)" in overlay
    assert "s.plates.append(boxPlate(layer.shape, layer.item));" in overlay
    assert (
        'readSetting(SETTING, "on") !== "off"' in overlay and 't("ui.data.lightbox.show_labels")' in overlay
    )
    assert "marks?.control, closeX" in read_static("js", "components", "lightbox.js")
