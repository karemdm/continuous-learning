"""The pt and en texts have the same keys and the same placeholders, and cover every error code."""

import json
import re
from pathlib import Path

from continuous_learning.errors import ERROR_CODES, LANGUAGES

I18N = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "i18n"
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def load(lang: str) -> dict[str, str]:
    return json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))


def test_pt_and_en_have_the_same_keys():
    pt, en = load("pt"), load("en")
    assert sorted(set(pt) ^ set(en)) == []


def test_every_registered_error_code_has_a_text_in_both_languages():
    for lang in LANGUAGES:
        texts = load(lang)
        missing = sorted(code for code in ERROR_CODES if not texts.get(f"error.{code}"))
        assert not missing, f"{lang}: no text for {missing}"


def test_every_error_text_belongs_to_a_registered_code():
    for lang in LANGUAGES:
        keys = {key for key in load(lang) if key.startswith("error.")}
        assert keys == {f"error.{code}" for code in ERROR_CODES}


def test_placeholders_are_identical_in_pt_and_en():
    pt, en = load("pt"), load("en")
    differing = {
        key: (sorted(set(PLACEHOLDER.findall(pt[key]))), sorted(set(PLACEHOLDER.findall(en[key]))))
        for key in pt.keys() & en.keys()
        if set(PLACEHOLDER.findall(pt[key])) != set(PLACEHOLDER.findall(en[key]))
    }
    assert not differing, f"placeholders differ: {differing}"


def test_texts_are_not_empty():
    for lang in LANGUAGES:
        assert all(text.strip() for text in load(lang).values())
