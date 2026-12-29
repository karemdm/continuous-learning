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
    assert "drawBox(context, layer.shape, layer.item.color, size, layer.suggested);" in overlay
    assert "classChip(item)" in overlay and "classSwatch(item)" in overlay
    assert 'readSetting(SETTING, "on") !== "off"' in overlay and 't("ui.data.show_labels")' in overlay
    assert "marks?.control, closeX" in read_static("js", "components", "lightbox.js")


@needs_node
def test_the_image_viewer_draws_the_pending_suggestions_after_the_objects_marked_apart():
    drawn = node_json(
        ("components", "label", "label-overlay.js"),
        "drawnShapes",
        'drawnShapes({objects: [{id: "b1", kind: "box", bbox: [0, 0, 1, 1]}], suggestions: ['
        '{id: "s1", kind: "box", bbox: [0.1, 0.1, 0.2, 0.2]}, {id: "s2", kind: "class", class: "c001"},'
        '{id: "s3", kind: "box", bbox: [0, 0, 1, 1], level: "uncertain"}]})'
        ".map((item) => [item.shape.id, item.suggested])",
    )
    assert drawn == [["b1", False], ["s1", True], ["s3", "uncertain"]]  # a suggestion is dashed by its level
    overlay = read_static("js", "components", "label", "label-overlay.js")
    assert "boxPlate(layer.shape, layer.item, layer.suggested)" in overlay
    # a suggested mask or region fills its pixels (the PNG of the suggestion) and its box frames them
    assert "`${suggested ? guesses : path}/masks/${encodeURIComponent(shape.id)}.png`" in overlay
    assert 'PIXEL_KINDS = new Set(["mask", "region"])' in overlay
    css = read_static("css", "data.css")
    assert ".lightbox-plate.is-suggested { border: var(--suggest-dash-w) dashed" in css
    assert ".lightbox-plate.is-dont_know { border-style: dotted; }" in css
