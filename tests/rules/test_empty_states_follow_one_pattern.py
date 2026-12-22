"""The empty states of Data, Label, Models and Evaluate follow one pattern (docs/UX.md 5.2).

Each has a title (h2) and a sentence, its way forward is a primary button, and none is centred or narrowed on
its own (only the Data drop zone is centred, as the target of a drop).
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
WEB = ROOT / "web"
JS = WEB / "static" / "js"


def test_data_and_label_empty_states_have_a_title_and_a_sentence():
    page = (WEB / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="data-empty-title" data-i18n="ui.data.empty.title"' in page
    assert '<p data-i18n="ui.data.empty.body">' in page
    label = page[page.index('id="label-empty"') :]
    label = label[: label.index("</section>")]
    assert '<h2 id="label-empty-title">' in label
    for path in (JS / "components" / "label" / "label-empty.js",):
        text = path.read_text(encoding="utf-8")
        assert '#label-empty-title").textContent = t(EMPTY_TITLES[textKey])' in text
        assert '"ui.label.no_classes": "ui.label.no_classes_title"' in text


def test_every_title_key_exists_in_both_languages():
    for lang in ("en", "pt"):
        texts = json.loads((ROOT / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for key in (
            "ui.data.empty.title",
            "ui.label.no_classes_title",
            "ui.label.nothing_yet_title",
            "ui.label.no_images_title",
        ):
            assert texts.get(key), f"{lang}: {key}"


def test_the_models_empty_states_lead_with_a_primary_button():
    for name in ("run-list.js", "version-list.js"):
        text = (JS / "components" / name).read_text(encoding="utf-8")
        line = next(row for row in text.splitlines() if 'class: "empty"' in row)
        assert 'class: "btn btn-primary"' in line and "btn-secondary" not in line, name


def test_evaluate_is_not_centred_or_narrowed():
    css = (WEB / "static" / "css" / "models.css").read_text(encoding="utf-8")
    for rule in re.findall(r"[^{}]*\.evaluate-empty[^{]*\{([^}]*)\}", css):
        assert "align-items" not in rule and "max-inline-size" not in rule and "margin-inline" not in rule
