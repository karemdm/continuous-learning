"""One quotation mark and one ellipsis in every text, in both languages (#1182).

A quoted name or button label is written between curly marks, “like this”; an ellipsis is one character.
"""

import json
from pathlib import Path

I18N = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "i18n"


def load(lang: str) -> dict[str, str]:
    return json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))


def test_quotes_are_curly_and_balanced_and_no_text_uses_straight_or_french_quotes():
    for lang in ("pt", "en"):
        for key, text in load(lang).items():
            assert '"' not in text and "«" not in text and "»" not in text, f"{lang} {key}: {text}"
            assert text.count("“") == text.count("”"), f"{lang} {key}: {text}"


def test_an_ellipsis_is_the_one_character_never_three_dots():
    for lang in ("pt", "en"):
        for key, text in load(lang).items():
            assert "..." not in text, f"{lang} {key}: {text}"
