import json
import re

from tests.continuous_learning.web.page_helpers import (
    read_box_screen,
    read_label_css,
    read_polygon_editor,
    read_shapes_group,
)

from continuous_learning.web.pages import STATIC_DIR


def test_a_cut_starts_only_on_a_polygon_and_says_so_before_any_point_is_drawn():
    editor = read_polygon_editor()
    assert 'if (s.mode === "cut" && !startCut(s, point)) {' in editor
    # none selected: the polygon under the first point is selected; none there: the HUD says why
    assert "function startCut(s, point) {" in editor and "select(s, id);" in editor
    assert 'say(s, selected === null ? "ui.shapes.cut.no_target" : "ui.shapes.cut.outside");' in editor
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "ui.shapes.cut.no_target" in texts and "ui.shapes.hud.cut" in texts


def test_the_polygon_strip_converts_to_a_mask_and_simplifies_what_came_from_a_mask():
    editor = read_polygon_editor()
    sam = read_shapes_group("sam")
    screen = read_box_screen()
    assert (
        'commit(s, s.shapes.map((shape) => (shape.id === polygon.id ? made : shape)), "convert");' in editor
    )
    assert 'kind !== "simplify"' in editor  # an edited polygon no longer follows its traced outline
    assert 's.simplifySlider.addEventListener("change"' in editor  # one undo step per release
    assert "s.service.outline({ image_id: target, png: item.png })" in sam
    assert 'readSetting(KEEP_KEY, "mask")' in sam
    assert "outline: (body) => api(`${path}/outline`" in screen
    css = read_label_css()
    assert ".poly-convert" in css and "min-block-size: 36px" in css
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert (
        texts["en"]["ui.shapes.convert"] == "Convert to mask"
        and texts["pt"]["ui.shapes.convert"] == "Converter em máscara"
    )
    assert (
        texts["en"]["ui.sam.keep.polygon"] == "Polygon" and texts["pt"]["ui.sam.keep.polygon"] == "Polígono"
    )
    keys = re.findall(
        r'"(ui\.(?:shapes\.(?:convert|simplif|done\.(?:convert|simplify))|sam\.keep|sam\.outline_failed|sam\.accepted_polygon)[a-z_.]*)"',
        editor + sam,
    )
    assert keys
    for key in keys:
        assert key in texts["en"] and key in texts["pt"], key
