"""A module path written in a docstring or a comment points at a file that exists.

A reference such as ``ml/learning/auto_learn.py`` or ``data/groups.kept_apart`` (a layer folder, the
folders below it and a module, with or without the name of something inside it) must resolve to a module
of ``src/continuous_learning``. A later move of a module fails here instead of leaving a stale path.
"""

import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
LAYERS = "core|projects|labeling|data|ml|archive|web|cli_api"
REFERENCE = re.compile(rf"``?((?:{LAYERS})/[A-Za-z_/]+)(\.[A-Za-z_]+)?``?")


def _resolves(base: str, suffix: str) -> bool:
    if suffix == ".js":
        return (SOURCE / "web" / "static" / "js" / f"{base}.js").exists() or (SOURCE / f"{base}.js").exists()
    if (SOURCE / f"{base}.py").exists():
        return True
    return not suffix and (SOURCE / base).is_dir()


def test_every_module_path_in_a_docstring_or_comment_resolves():
    stale = []
    for path in sorted(SOURCE.rglob("*")):
        if path.suffix not in {".py", ".js"}:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in REFERENCE.finditer(line):
                if not _resolves(match.group(1), match.group(2) or ""):
                    stale.append(
                        f"{path.relative_to(SOURCE).as_posix()}:{number} {match.group(0).strip('`')}"
                    )
    assert not stale, stale
