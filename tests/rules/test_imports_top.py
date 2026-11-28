"""Imports live at the top of the module, never inside a function.

Ruff's PLC0415 enforces the same; this AST rule is kept as a second, tool-independent check.
"""

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def imports_in_functions(tree: ast.AST) -> list[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, FUNCTIONS):
            lines.update(
                child.lineno for child in ast.walk(node) if isinstance(child, (ast.Import, ast.ImportFrom))
            )
    return sorted(lines)


def test_detector_finds_an_import_in_a_function():
    assert imports_in_functions(ast.parse("def f():\n    import os\n")) == [2]


def test_detector_accepts_top_level_imports():
    assert imports_in_functions(ast.parse("import os\n\n\ndef f():\n    return os\n")) == []


def test_no_imports_inside_functions_in_src():
    offenders = {
        path.relative_to(SOURCE).as_posix(): lines
        for path in sorted(SOURCE.rglob("*.py"))
        if (lines := imports_in_functions(ast.parse(path.read_text(encoding="utf-8"))))
    }
    assert not offenders, f"imports inside functions (move them to the top): {offenders}"
