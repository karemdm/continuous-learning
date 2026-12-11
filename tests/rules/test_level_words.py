"""The levels of a suggestion are names: Likely / Provável, Uncertain / Incerta, Don't know / Não sei.
(UX.md 4.4).

Each is written with its capital and never inflected, and the counts name the level first (#1216).
"""

import json
import re
from pathlib import Path

I18N = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "i18n"


def load(lang: str) -> dict[str, str]:
    return json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))


def test_pt_writes_the_level_words_with_a_capital_and_never_in_the_plural_for_a_count():
    for key, text in load("pt").items():
        assert not re.search(r"\b(prováve(l|is)|incertas?)\b", text), f"{key}: {text}"
    # a count is "Provável: 58", not "58 Provável" or "58 prováveis"
    pt = load("pt")
    rest = pt["ui.models.card.suggested_rest"]
    assert rest == "Provável: {likely} · Incerta: {uncertain} · Não sei: {rest}"
    assert pt["ui.models.runs.levels"] == "Sugestões (Provável: {a} · Incerta: {b} · Não sei: {c})"
    assert pt["ui.evaluate.measure.likely"].startswith("Provável: {n}")


def test_en_counts_name_the_level_first_in_the_same_way():
    en = load("en")
    rest = en["ui.models.card.suggested_rest"]
    assert rest == "Likely: {likely} · Uncertain: {uncertain} · Don't know: {rest}"
    assert en["ui.models.runs.levels"] == "Suggestions (Likely: {a} · Uncertain: {b} · Don't know: {c})"
    assert en["ui.evaluate.measure.likely"].startswith("Likely: {n}")
    for key in ("ui.boxbatch.button", "ui.maskbatch.button", "ui.reason.box_accept_likely"):
        assert "likely" not in en[key].replace("box_accept_likely", ""), key
