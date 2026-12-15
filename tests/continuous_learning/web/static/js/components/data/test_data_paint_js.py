import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_select_all_shown_becomes_clear_selection_when_every_shown_image_is_selected():
    # issue #1357: the button turned disabled and only the selection bar could clear the selection
    expression = "[[5, 5], [5, 2], [0, 0]].map(([n, k])=> allShownSelected({info: {loaded: n, selected: k}}))"
    module = ("components", "data", "data-paint.js")
    assert node_json(module, "allShownSelected", expression) == [True, False, False]
    paint = read_static("js", "components", "data", "data-paint.js")
    assert '"ui.data.selection.clear_all" : "ui.data.selection.select_all"' in paint
    assert "selectAll.disabled = loaded === 0;" in paint
    selection = read_static("js", "components", "data", "data-selection.js")
    assert "(allShownSelected(s) ? grid.clearSelection() : grid.selectAll())" in selection
    assert texts("en")["ui.data.selection.clear_all"] == "Clear selection ({count})"
    assert texts("pt")["ui.data.selection.clear_all"] == "Limpar seleção ({count})"


def test_the_data_header_says_how_many_images_are_kept_to_measure():
    # the progress leaves the reference images out, so the header names them to make the numbers add up
    paint = read_static("js", "components", "data", "data-paint.js")
    assert "ui.data.count.references" in paint and "ui.labeled.report.reference_hint" in paint
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{number}" in texts["ui.data.count.references"]
