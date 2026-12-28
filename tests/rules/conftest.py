"""Helpers shared by the rule tests: the interface texts of each language."""

import json
from pathlib import Path

I18N = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "i18n"


def load(lang: str) -> dict[str, str]:
    """Read the interface texts of ``lang`` (``en`` or ``pt``) as a key-to-text map."""
    return json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))
