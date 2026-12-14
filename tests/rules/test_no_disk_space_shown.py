"""No screen shows how much disk space something takes or frees (#621)."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
SIZE_CODE = re.compile(
    r"formatBytes|formatSize|BYTE_UNITS|\.bytes\b|_bytes\b|"
    r"unit:\s*\"(kilo|mega|giga|tera)byte\""
)
SIZE_PARAM = re.compile(r"\{(mb|bytes)\}|\b\d+([.,]\d+)?\s?(kB|MB|GB|TB)\b|\((kB|MB|GB)\)")


def _texts(lang: str) -> dict[str, str]:
    return json.loads((ROOT / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))


# The one place a size is shown: the consent dialog of a download says how big it is (#1143), so the person
# who agrees knows what they agree to. It is the size of the download, not the space of anything kept. The
# search by text only reads whether a first search downloads something (``download_bytes > 0``), never a size.
DOWNLOAD_SIZE = {"format.js", "learn-panel.js", "text-search-state.js"}


def test_the_scripts_never_format_a_size_on_disk():
    found = [
        path.name
        for path in (ROOT / "web" / "static" / "js").rglob("*.js")
        if path.name not in DOWNLOAD_SIZE and SIZE_CODE.search(path.read_text(encoding="utf-8"))
    ]
    assert not found, found


def test_no_text_has_a_slot_or_a_figure_for_a_size_on_disk():
    for lang in ("en", "pt"):
        found = [key for key, text in _texts(lang).items() if SIZE_PARAM.search(text)]
        assert not found, (lang, found)
