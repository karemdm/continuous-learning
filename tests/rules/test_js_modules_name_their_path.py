"""Every module of the interface names its own path in its ``@module`` tag, so the tag still leads to the file
after a move (``components/label/label-info.js`` is ``@module components/label/label-info``).

``first-paint.js`` is a classic script, not a module, and has no tag.
"""

import re
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web" / "static" / "js"
CLASSIC = {"first-paint.js"}


def test_every_js_module_names_its_path_in_its_module_tag():
    wrong = []
    for path in sorted(SCRIPTS.rglob("*.js")):
        name = path.relative_to(SCRIPTS).as_posix()
        if name in CLASSIC:
            continue
        found = re.search(r"@module (\S+)", path.read_text(encoding="utf-8"))
        if found is None or found.group(1) != name.removesuffix(".js"):
            wrong.append(f"{name}: {found.group(1) if found else 'no @module'}")
    assert wrong == []
