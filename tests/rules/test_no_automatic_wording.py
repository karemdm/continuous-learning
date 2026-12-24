"""No text a person reads says "automatic": it says what really happens, the rule or the value."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
AUTOMATIC = re.compile(r"autom[aá]t", re.IGNORECASE)


def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def test_no_interface_text_says_automatic():
    for lang in ("en", "pt"):
        texts = json.loads((ROOT / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert [key for key, text in texts.items() if AUTOMATIC.search(text)] == [], lang


def test_no_family_manifest_says_automatic_in_a_label_or_a_help():
    found = [
        manifest.parent.name
        for manifest in (ROOT / "ml" / "families").glob("*/manifest.json")
        if any(AUTOMATIC.search(text) for text in _strings(json.loads(manifest.read_text(encoding="utf-8"))))
    ]
    assert found == []
