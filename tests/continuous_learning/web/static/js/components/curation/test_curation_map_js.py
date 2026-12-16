from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_the_curation_map_fills_the_window_height_side_by_side_and_stays_square_when_stacked():
    # from 1100 px the map is the window less its head;
    # the room above and under is measured (a fixed 200 px left it 144 px below the fold), at least 480 px
    code = "[mapHeight(1200, {width: 1920, height: 1000}, 402), "
    code += (
        "mapHeight(700, {width: 1440, height: 900}, 442), mapHeight(500, {width: 900, height: 900}, 300), "
    )
    code += "mapHeight(900, {width: 1000, height: 1200}), "
    code += "mapHeight(1200, {width: 1920, height: 1080}, 300.6)]"
    module = ("components", "curation", "curation-map.js")
    assert node_json(module, "mapHeight", code) == [598, 480, 500, 640, 779]
    source = read_static("js", "components", "curation", "curation-map.js")
    assert "roomAround(m))" in source and "observer.observe(document.body);" in source


def test_the_map_canvas_takes_keys_as_an_application_and_points_to_their_list():
    script = read_static("js", "components", "curation", "curation-map.js")
    assert 'role: "application", "aria-describedby": "cur-map-keys"' in script
    assert 'id: "cur-map-keys", text: t("ui.curation.map.keys")' in script
    assert 'role: "img"' not in script


def test_the_hover_tip_asks_for_a_thumbnail_only_where_the_pointer_rests():
    code = read_static("js", "components", "curation", "curation-map.js")
    assert "const TIP_REST_MS = 120;" in code and "m.tipTimer = window.setTimeout(() => {" in code
    assert "m.tipName.textContent = m.data.ids[index];" in code  # the name shows at once
    assert code.count("/thumb`") == 1


def test_the_map_writes_its_toolbar_again_when_the_language_changes():
    code = read_static("js", "components", "curation", "curation-map.js")
    assert "if (m.language === currentLanguage()) {" in code
    assert code.count("buildToolbar(m, {") == 1 and code.count("buildZoomControls(m)") == 1
    repaint = code[code.index("function repaint(m) {") :]
    assert repaint.index("paintTexts(m);") < repaint.index("syncToolbar(m);")
