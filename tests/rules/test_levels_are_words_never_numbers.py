"""A suggestion shows its level as an icon and a word, with the model score beside it, never a percentage.

The texts that carry a level or a suggestion (the level words, the suggestion and provenance sentences, the
legend) have no ``%`` and no digit; the score is a decimal written with the mark of the language, beside the
word, and its texts never say it as a percentage. The chip never reads the margin or the similarity of a
suggestion.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
CHIP = ROOT / "web" / "static" / "js" / "components" / "provenance-chip.js"
PREFIXES = ("ui.learn.level.", "ui.learn.suggestion.", "ui.learn.rejected_", "ui.provenance.")


@pytest.mark.parametrize("lang", ["pt", "en"])
def test_level_and_provenance_texts_have_no_percentage_or_digit(lang):
    texts = json.loads((ROOT / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
    found = {key: text for key, text in texts.items() if key.startswith(PREFIXES)}
    assert len(found) >= 10
    bad = {key: text for key, text in found.items() if "%" in text or re.search(r"[0-9]", text)}
    assert not bad


@pytest.mark.parametrize("lang", ["pt", "en"])
def test_score_texts_have_no_percentage(lang):
    texts = json.loads((ROOT / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
    found = {key: text for key, text in texts.items() if key.startswith("ui.learn.score.")}
    assert len(found) >= 5
    assert not [key for key, text in found.items() if "%" in text]


def test_the_chips_write_the_score_as_a_decimal_never_a_percentage():
    code = CHIP.read_text(encoding="utf-8")
    assert "formatDecimal(" in code
    assert "formatPercent" not in code and "%" not in code
    assert "similarity" not in code and "margin" not in code
