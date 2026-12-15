"""One name per thing in the texts: images kept to measure, and current versus latest.

The images the model is measured on are "reservadas para medir" in pt and "kept to measure" in en;
"reference" names only their hidden labels, never the set or its count.
"Current" (atual) is the pinned version, never the latest one.
"""

import json
import re
from pathlib import Path

I18N = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "i18n"
OLD_NAMES = {
    "pt": re.compile(
        r"imagens? de referência|conjunto de referência|tira da medida|guardad\w+ para medir"
        r"|Referência: [\d{]",
        re.IGNORECASE,
    ),
    "en": re.compile(
        r"reference images?|reference set|held to measure|set aside|Reference: [\d{]", re.IGNORECASE
    ),
}


def load(lang: str) -> dict[str, str]:
    return json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))


def test_no_text_calls_the_images_kept_to_measure_by_another_name():
    for lang, pattern in OLD_NAMES.items():
        found = sorted(key for key, text in load(lang).items() if pattern.search(text))
        assert not found, f"{lang}: another name for the images kept to measure in {found}"


def test_the_source_of_the_suggestions_is_not_called_current():
    for lang in ("pt", "en"):
        assert "atual" not in load(lang)["ui.review.source"].lower()
        assert "current" not in load(lang)["ui.review.source"].lower()
