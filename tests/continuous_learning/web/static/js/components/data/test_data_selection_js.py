import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_removing_images_from_the_project_refreshes_the_chips_and_says_what_each_choice_does():
    # issue #1167: the chips (To label, To review, Labeled) kept the old count after "Remove from project"
    selection = read_static("js", "components", "data", "data-selection.js")
    removing = selection[
        selection.index("async function removeImages") : selection.index("function confirmRemove")
    ]
    assert "s.grid.removeIds(answer.removed);" in removing and "readReview(s);" in removing
    assert 't("ui.data.remove.mode_good_hint")' in selection
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.data.remove.mode_trash_hint"] and texts["ui.data.remove.mode_good_hint"]
