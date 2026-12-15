import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_regions_panel_draws_no_empty_part_and_the_curation_tab_is_translated_in_pt():
    # issue #1420: a missing block was drawn as the text "null"; the pt tab read "Curation"
    regions = read_static("js", "components", "curation", "curation-regions.js")
    assert "element.replaceChildren(...parts.filter(Boolean));" in regions
    words = json.loads((STATIC_DIR.parent.parent / "i18n" / "pt.json").read_text(encoding="utf-8"))
    assert words["ui.curation.tab"] == "Curadoria" and "Curation" not in words["ui.curation.overview_open"]
