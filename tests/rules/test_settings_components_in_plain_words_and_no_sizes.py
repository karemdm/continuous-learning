"""The install and remove cards use plain words, and Settings shows no size, no path and no command (#610)."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
JS = ROOT / "web" / "static" / "js"
JARGON = re.compile(r"pacote|package|ambiente de ML|ML environment|\bextras?\b|\bpip\b", re.IGNORECASE)
SIZE = re.compile(r"\b\d+([.,]\d+)?\s?(KB|MB|GB|TB|bytes?)\b|\{size\}|\bfree[ds]?\b|libera", re.IGNORECASE)
PLAIN_KEYS = re.compile(
    r"^(ui\.models\.(install|remove)\.(?!details)|ui\.models\.reason\.needs_extra|ui\.components\.(?!technical)|"
    r"error\.(install_consent_required|ml_env_external|ml_env_create_failed|extra_in_use))"
)
SETTINGS_KEYS = re.compile(r"^(ui\.components\.|ui\.storage\.)")


def texts(lang: str) -> dict[str, str]:
    return json.loads((ROOT / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))


def test_the_install_and_remove_cards_name_no_package_extra_or_environment():
    for lang in ("pt", "en"):
        found = [k for k, text in texts(lang).items() if PLAIN_KEYS.match(k) and JARGON.search(text)]
        assert not found, f"{lang}: technical words outside the details: {found}"


def test_the_technical_names_stay_in_the_details():
    for lang in ("pt", "en"):
        data = texts(lang)
        assert "{missing}" in data["ui.models.install.details_body"]
        assert "{extra}" in data["ui.models.install.details_body"]
        assert "{extra}" in data["ui.components.technical"]
    code = (JS / "components" / "install-extra.js").read_text(encoding="utf-8")
    assert 'el("details"' in code and "ui.models.install.details_body" in code


def test_the_settings_texts_show_no_size_and_no_space():
    for lang in ("pt", "en"):
        found = [k for k, text in texts(lang).items() if SETTINGS_KEYS.match(k) and SIZE.search(text)]
        assert not found, f"{lang}: a size or free space in {found}"


def test_the_settings_scripts_never_format_a_size_a_path_or_a_command():
    for name in ("components-card.js", "storage-card.js"):
        code = (JS / "components" / name).read_text(encoding="utf-8")
        assert "formatBytes" not in code and ".bytes" not in code, name
        assert "pip install" not in code and "pip " not in code.replace("pip`", "").replace('"pip"', ""), name
