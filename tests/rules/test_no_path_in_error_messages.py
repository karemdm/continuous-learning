"""No error text shows a path of the file system or the raw text of a failure; the log has them (#599)."""

import json
from pathlib import Path

from continuous_learning.core.errors import ERROR_CODES, LANGUAGES, PRIVATE_PARAMS, PRIVATE_REASON_CODES

I18N = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "i18n"


def load(lang: str) -> dict[str, str]:
    """Read the texts of one language.

    Args:
        lang: ``pt`` or ``en``.

    Returns:
        The map of text key to text.
    """
    texts: dict[str, str] = json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))
    return texts


def test_no_error_text_has_a_placeholder_for_a_path_or_a_failure_text():
    for lang in LANGUAGES:
        texts = load(lang)
        found = [
            code
            for code in sorted(ERROR_CODES)
            for name in PRIVATE_PARAMS
            if "{" + name + "}" in texts[f"error.{code}"]
        ]
        assert not found, f"{lang}: {found}"


def test_the_reason_of_a_failure_is_not_in_the_text_of_its_code():
    for lang in LANGUAGES:
        texts = load(lang)
        found = [code for code in sorted(PRIVATE_REASON_CODES) if "{reason}" in texts[f"error.{code}"]]
        assert not found, f"{lang}: {found}"
