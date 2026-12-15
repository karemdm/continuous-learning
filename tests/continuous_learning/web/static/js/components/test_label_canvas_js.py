from tests.continuous_learning.web.page_helpers import read_label_css, read_static


def test_the_canvas_has_the_five_layers_in_order_and_the_filter_is_view_only():
    script = read_static("js", "components", "label-canvas.js")
    assert 'LAYERS = ["image", "labels", "suggestions", "errors", "heatmap", "handles"]' in script
    assert 'setAttribute("type", "gamma")' in script and "setTune" in script
    css = read_label_css()
    assert ".canvas-layer { position: absolute; inset: 0; pointer-events: none; }" in css


def test_the_canvas_fits_the_image_again_when_the_strips_around_it_settle():
    script = read_static("js", "components", "label-canvas.js")
    # the frame remembers the panel size it was placed for and checks it on the next animation frame: the
    # resize observer stays silent when the panel goes back to its size after a passing redraw (#682)
    assert "placedFor = `${box.width}x${box.height}`;" in script
    assert "s.settling = requestAnimationFrame(() => settled(s));" in script
    assert "if (`${box.width}x${box.height}` !== s.placedFor) {" in script
    assert "  s.onZoom(s.zoom);\n  settle(s);\n}" in script
    assert "new ResizeObserver(() => apply(s)).observe(element);" in script
