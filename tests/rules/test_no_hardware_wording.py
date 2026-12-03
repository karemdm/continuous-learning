"""No screen or message talks about the computer the app runs on or its hardware (#579)."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
COMPUTER = re.compile(
    r"this (computer|machine)|(est[ea]|neste|deste) computador|(nest|dest|est)a máquina|laptop", re.IGNORECASE
)
ROOT_REPO = Path(__file__).resolve().parents[2]
HARDWARE = re.compile(
    r"processor|processador|GPU memory|memória da GPU|No GPU found|Nenhuma GPU encontrada|"
    r"(fast|slow|rápida|lenta|usable|utilizáveis?|default|padrão|recommended|recomendada) (here|aqui)",
    re.IGNORECASE,
)
MODEL_KEYS = re.compile(
    r"^(ui\.models\.(picker|speed|reason|param|train|device|run|runs|card)\.|error\.(device|family))"
)


def _texts(lang: str) -> dict[str, str]:
    return json.loads((ROOT / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))


def test_no_text_names_the_computer():
    for lang in ("en", "pt"):
        found = [key for key, text in _texts(lang).items() if COMPUTER.search(text)]
        assert not found, (lang, found)


def test_no_text_names_a_processor_a_gpu_memory_or_a_speed_here():
    for lang in ("en", "pt"):
        found = [key for key, text in _texts(lang).items() if HARDWARE.search(text)]
        assert not found, (lang, found)


def test_the_scripts_and_templates_write_no_hardware_wording():
    files = [*(ROOT / "web" / "static" / "js").rglob("*.js"), *(ROOT / "web" / "templates").rglob("*.html")]
    found = [path.name for path in files if HARDWARE.search(path.read_text(encoding="utf-8"))]
    assert not found, found


def test_the_scripts_templates_and_docs_never_name_the_computer():
    files = [
        *(ROOT / "web" / "static").rglob("*.js"),
        *(ROOT / "web" / "static").rglob("*.css"),
        *(ROOT / "web" / "templates").rglob("*.html"),
        *(ROOT_REPO / "docs").rglob("*.md"),
        ROOT_REPO / "README.md",
    ]
    found = [path.name for path in files if COMPUTER.search(path.read_text(encoding="utf-8"))]
    assert not found, found
