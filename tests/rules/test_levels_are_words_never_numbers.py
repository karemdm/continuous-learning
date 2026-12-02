"""A suggestion shows its level as an icon and a word, never a percentage, a score or a margin.

The texts that carry a level or a suggestion (the level words, the suggestion and provenance sentences, the
legend) have no ``%`` and no digit, and the chip that draws a suggestion never reads its score. The numbers
of a suggestion (``top[].score``, ``near[].similarity``) stay in the Info tab, never on a face, a list or a
tooltip.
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


def test_the_chips_never_read_a_score():
    code = CHIP.read_text(encoding="utf-8")
    assert "score" not in code and "similarity" not in code and "margin" not in code and "%" not in code
