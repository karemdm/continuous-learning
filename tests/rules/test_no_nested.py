"""No function or class is defined inside the body of a function.

A nested ``def``/``async def``/``class`` hides code from tests and from readers: it cannot be imported, called
or covered on its own. Move it to module level (or to a method of a class). Methods of a class and lambdas are
fine; what counts is a definition whose nearest enclosing scope is a function.

Only ``src`` is checked. Tests are exempt: a fake defined inside a test (a function it monkeypatches in,
which closes over the state of that test) belongs to that one test.
"""

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def nested_definitions(tree: ast.AST) -> list[str]:
    found: list[str] = []
    stack: list[tuple[ast.AST, list[str], bool]] = [(tree, [], False)]
    while stack:
        node, names, in_function = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (*FUNCTIONS, ast.ClassDef)):
                if in_function:
                    found.append(".".join([*names, child.name]))
                stack.append((child, [*names, child.name], isinstance(child, FUNCTIONS)))
            else:
                stack.append((child, names, in_function))
    return sorted(found)


def test_detector_finds_nested_definitions():
    tree = ast.parse("def a():\n    def b():\n        pass\n    class C:\n        pass\n")
    assert nested_definitions(tree) == ["a.C", "a.b"]


def test_detector_accepts_methods_and_lambdas():
    tree = ast.parse("class A:\n    def m(self):\n        return lambda: 1\n")
    assert nested_definitions(tree) == []


def test_no_nested_definitions_in_src():
    offenders = {
        path.relative_to(SOURCE).as_posix(): names
        for path in sorted(SOURCE.rglob("*.py"))
        if (names := nested_definitions(ast.parse(path.read_text(encoding="utf-8"))))
    }
    assert not offenders, f"definitions nested in a function (move them to module level): {offenders}"
