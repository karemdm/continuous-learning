"""One blank line separates two top-level statements that are not a function or a class.

``ruff format`` keeps up to two blank lines between top-level statements, as Black does, and pycodestyle's
E303 only flags more than two, so neither tool asks for one blank line between two constants; this rule does.
Two blank lines stay around functions and classes.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCKS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def double_gaps(source: str) -> list[int]:
    """Give the lines that start two blank lines between two top-level statements, neither a block."""
    lines = source.splitlines()
    body = ast.parse(source).body
    found: list[int] = []
    for before, after in zip(body, body[1:], strict=False):
        if isinstance(before, BLOCKS) or isinstance(after, BLOCKS):
            continue
        gap = lines[before.end_lineno : after.lineno - 1]
        found.extend(
            before.end_lineno + number + 1
            for number in range(len(gap) - 1)
            if not gap[number].strip() and not gap[number + 1].strip()
        )
    return found


def test_detector_finds_two_blank_lines_between_constants():
    assert double_gaps("A = 1\n\n\nB = 2\n") == [2]


def test_detector_accepts_one_blank_line_and_two_around_a_function():
    assert double_gaps("A = 1\n\nB = 2\n\n\ndef f():\n    return A\n\n\nC = 3\n") == []


def test_no_two_blank_lines_between_top_level_statements():
    offenders = {
        path.relative_to(ROOT).as_posix(): lines
        for folder in ("src", "tests")
        for path in sorted((ROOT / folder).rglob("*.py"))
        if (lines := double_gaps(path.read_text(encoding="utf-8")))
    }
    assert not offenders, f"two blank lines between top-level statements (keep one): {offenders}"
