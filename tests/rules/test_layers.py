"""The packages of the application import only the layers below them.

From the bottom: ``core`` (with ``paths`` and the package root), ``projects``, ``labeling``, ``data``, ``ml``,
``archive``, ``web``, ``cli_api``, then the entry points ``cli`` and ``__main__``. A module imports its own
package and the packages below it, never one above, so the order of the layers has no cycle.
"""

import ast
from pathlib import Path

PACKAGE = "continuous_learning"
SOURCE = Path(__file__).resolve().parents[2] / "src" / PACKAGE
LAYERS: dict[str, int] = {
    "": 0,
    "core": 0,
    "paths": 0,
    "projects": 1,
    "labeling": 2,
    "data": 3,
    "ml": 4,
    "archive": 5,
    "web": 6,
    "cli_api": 7,
    "cli": 8,
    "__main__": 9,
}


def layer_of(relative: Path) -> str:
    """The layer of a module: its top-level package, or its own name for a module at the top."""
    if len(relative.parts) > 1:
        return relative.parts[0]
    return "" if relative.stem == "__init__" else relative.stem


def imported_layers(tree: ast.AST) -> list[str]:
    """The layers of the application a module imports, in the order they appear."""
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == PACKAGE:
            names = [f"{PACKAGE}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if parts[0] == PACKAGE:
                found.append(parts[1] if len(parts) > 1 and parts[1] in LAYERS else "")
    return found


def back_edges(relative: Path, tree: ast.AST) -> list[str]:
    """The imports of a module that point at a higher layer, as ``<module> -> <layer>``."""
    own = layer_of(relative)
    return [
        f"{relative.as_posix()} -> {target}"
        for target in imported_layers(tree)
        if target != own and LAYERS[target] > LAYERS[own]
    ]


def test_detector_finds_an_import_of_a_higher_layer():
    tree = ast.parse(
        "from continuous_learning.ml.core.split import x\n"
        "import continuous_learning.core.storage\n"
        "from continuous_learning import web\n"
    )
    assert back_edges(Path("data/groups.py"), tree) == ["data/groups.py -> ml", "data/groups.py -> web"]
    assert back_edges(Path("web/app.py"), tree) == []


def relative_imports(tree: ast.AST) -> list[int]:
    """The lines of the relative imports of a module (``from . import x``), which the layers cannot follow."""
    return [node.lineno for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level]


def test_detector_finds_a_relative_import():
    assert relative_imports(ast.parse("import os\nfrom ..web import x\n")) == [2]
    assert relative_imports(ast.parse("from continuous_learning.web import x\n")) == []


def test_every_package_has_a_layer():
    packages = {path.name for path in SOURCE.iterdir() if (path / "__init__.py").is_file()}
    modules = {path.stem for path in SOURCE.glob("*.py") if path.stem != "__init__"}
    assert packages | modules <= set(LAYERS)


def test_no_package_imports_a_layer_above_it():
    found: list[str] = []
    for path in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found.extend(back_edges(path.relative_to(SOURCE), tree))
    assert found == []


def test_every_import_in_src_is_absolute():
    found = {
        path.relative_to(SOURCE).as_posix(): lines
        for path in sorted(SOURCE.rglob("*.py"))
        if (lines := relative_imports(ast.parse(path.read_text(encoding="utf-8"))))
    }
    assert found == {}
