"""The row "Learn again on its own" says counts in words, never a percentage (it is a count of examples)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
ROW = ROOT / "web" / "static" / "js" / "components" / "auto-learn-row.js"


def test_no_text_of_the_row_has_a_percent_sign():
    for lang in ("en", "pt"):
        texts = json.loads((ROOT / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        shown = {key: text for key, text in texts.items() if key.startswith("ui.learn.auto.")}
        assert shown and not [key for key, text in shown.items() if "%" in text]


def test_the_row_never_formats_a_percentage():
    source = ROW.read_text(encoding="utf-8")
    assert "formatPercent" not in source and "%" not in source.replace("${", "")
