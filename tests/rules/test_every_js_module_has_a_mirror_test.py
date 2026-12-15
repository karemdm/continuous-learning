"""Every script of the interface has a mirror test file, as every Python module does.

``src/continuous_learning/web/static/js/shell/key-catalog.js`` is tested by
``tests/continuous_learning/web/static/js/shell/test_key_catalog_js.py`` (the rule of ``test_layout.py``).

``js_mirror_allowlist.json`` lists the scripts that have no test file of their own today. It may only shrink:
a script that gains its test file must leave the list, and a new script needs its test file from the start.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "continuous_learning"
TESTS = ROOT / "tests" / "continuous_learning"
ALLOWLIST = Path(__file__).with_name("js_mirror_allowlist.json")


def mirror(script: Path) -> Path:
    """The test file of a script: ``a-b.js`` is tested by ``test_a_b_js.py`` in the mirrored folder."""
    relative = script.relative_to(SOURCE)
    return TESTS / relative.parent / f"test_{relative.name.replace('-', '_').replace('.', '_')}.py"


def scripts_without_test() -> set[str]:
    """The scripts under ``web/static``, relative to ``src/continuous_learning``, that have no mirror test."""
    return {
        script.relative_to(SOURCE).as_posix()
        for script in sorted((SOURCE / "web" / "static").rglob("*.js"))
        if not mirror(script).exists()
    }


def test_the_mirror_of_a_script_follows_the_layout_rule():
    script = SOURCE / "web" / "static" / "js" / "shell" / "key-catalog.js"
    assert mirror(script) == TESTS / "web" / "static" / "js" / "shell" / "test_key_catalog_js.py"


def test_every_script_has_a_mirror_test():
    allowed = set(json.loads(ALLOWLIST.read_text(encoding="utf-8")))
    missing = sorted(scripts_without_test() - allowed)
    assert not missing, f"add tests/continuous_learning/web/static/.../test_<name>_js.py for: {missing}"


def test_the_allowlist_only_shrinks():
    allowed = set(json.loads(ALLOWLIST.read_text(encoding="utf-8")))
    stale = sorted(allowed - scripts_without_test())
    assert not stale, (
        f"these scripts have a test file now or are gone: remove them from {ALLOWLIST.name}: {stale}"
    )
