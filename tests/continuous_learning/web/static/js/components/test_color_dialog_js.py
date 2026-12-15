import json

from tests.continuous_learning.web.page_helpers import COMPONENTS

from continuous_learning.web.pages import STATIC_DIR


def test_the_dialog_offers_the_palette_first_and_the_picker_behind_more_colours():
    script = (COMPONENTS / "color-dialog.js").read_text(encoding="utf-8")
    assert "createColorPicker" in script and "paletteColors()" in script
    assert '"aria-expanded"' in script and '"aria-controls": "color-picker"' in script
    assert script.index("group,") < script.index("picker.element,") < script.index('for: "color-hex"')
    assert "picker.set(" in script  # the palette and the hex field move the handles


def test_every_palette_swatch_has_a_colour_name_in_both_languages_and_the_dialog_layout_is_fixed():
    """Name first, hex as detail (#1208); the label sits on its own line (#1205); Esc keeps focus (#1207)."""
    script = (COMPONENTS / "color-dialog.js").read_text(encoding="utf-8")
    assert "ui.color.name.${index + 1}" in script
    for lang in ("en", "pt"):
        texts_lang = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        names = [texts_lang[f"ui.color.name.{n}"] for n in range(1, 13)]
        assert len(set(names)) == 12 and "" not in names
    css = (STATIC_DIR / "css" / "projects.css").read_text(encoding="utf-8")
    assert ".color-dialog .field-label { display: block; }" in css
    panel = (COMPONENTS / "class-panel.js").read_text(encoding="utf-8")
    pick = panel[panel.index("async function pickNewColor") :]
    pick = pick[: pick.index("\n}\n")]
    assert pick.index('value.trim() === ""') > pick.index(
        "color !== null"
    )  # only after a colour, and only if empty
