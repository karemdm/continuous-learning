from tests.continuous_learning.web.page_helpers import read_static


def test_the_eraser_on_a_selected_polygon_offers_to_convert_it():
    # the eraser did nothing and said nothing on a selected polygon
    stroke = read_static("js", "components", "shapes", "brush-stroke.js")
    assert 'if (chosen?.kind === "polygon") {\n      s.host.offerConvert();' in stroke
    edit = read_static("js", "components", "shapes", "polygon-edit.js")
    assert 'actionLabel: t("ui.shapes.convert"), onAction: () => convertToMask(s)' in edit
    assert '"ui.brush.hud.eraser_polygon"' in read_static("js", "components", "shapes", "brush-api.js")
