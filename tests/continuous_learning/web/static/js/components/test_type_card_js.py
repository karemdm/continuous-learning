import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_a_type_card_has_an_icon_and_the_name_of_the_badge_over_its_sentence():
    card = read_static("js", "components", "type-card.js")
    assert 'class: "type-icon", "aria-hidden": "true"' in card
    assert "t(`ui.type.${id}.chip`)" in card and "t(`ui.type.${id}.hint`)" in card
    for source in ("project-dialogs.js", "change-type-dialog.js"):
        assert "typeCard({ id: item.id" in read_static("js", "components", source)
    css = read_static("css", "projects.css")
    assert ".type-card:has(input:checked) { border-color: var(--brand);" in css
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for kind in ("classification", "detection", "segmentation", "anomaly"):
            assert texts[f"ui.type.{kind}.chip"] and texts[f"ui.type.{kind}.hint"]
