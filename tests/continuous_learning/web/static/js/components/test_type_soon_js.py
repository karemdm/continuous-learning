import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_models_and_evaluate_of_a_type_without_models_show_a_calm_notice_with_links_not_an_error():
    notice = read_static("js", "components", "type-soon.js")
    assert 'TYPE_NOT_AVAILABLE = "type_not_available"' in notice
    assert 'projectHref(projectId, "label")' in notice and 'projectHref(projectId, "data")' in notice
    assert "notice-danger" not in notice and "go_projects" not in notice
    assert 'class: "empty type-soon-state"' in notice and 'class: "btn btn-primary"' in notice
    assert "t(TITLE[page])" in notice
    for page in ("models.js", "evaluate.js"):
        source = read_static("js", "pages", page)
        assert "if (isTypeSoon(error))" in source and 'drawTypeSoon(shown.id, "' in source
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert {"ui.type_soon.text", "ui.next.open_label", "ui.type_soon.data"} <= set(texts)
        assert {"ui.type_soon.title.models", "ui.type_soon.title.evaluate"} <= set(texts)
        said = " ".join(value for key, value in texts.items() if key.startswith("ui.type_soon.")).lower()
        assert not {"future", "release", "versão", "futura", "yet", "ainda", "boxes", "caixas"} & set(
            said.replace(".", " ").split()
        )
