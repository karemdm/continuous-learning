"""Workers are isolated from the server: they run in the ML Python, which may not have the server installed.

A file under ``continuous_learning/ml/workers/`` (and the worker module of a family) imports only the standard
library, NumPy, the heavy ML packages and its neighbours in the same folder, never ``continuous_learning`` and
never a dependency of the server (FastAPI, pydantic, psutil...).
"""

import ast
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
WORKERS = SOURCE / "ml" / "workers"
FAMILIES = SOURCE / "ml" / "families"
ALLOWED_THIRD_PARTY = {
    "numpy",
    "torch",
    "torchvision",
    "timm",
    "sklearn",
    "cv2",
    "onnxruntime",
    "PIL",
    "open_clip",
    "safetensors",
    "transformers",
    "umap",
}


def imported_roots(tree: ast.AST) -> list[str]:
    roots: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.append("." if node.level else (node.module or "").split(".")[0])
    return roots


def forbidden(path: Path) -> list[str]:
    neighbours = {item.stem for item in path.parent.glob("*.py")}
    allowed = set(sys.stdlib_module_names) | ALLOWED_THIRD_PARTY | neighbours
    roots = imported_roots(ast.parse(path.read_text(encoding="utf-8")))
    return sorted({root for root in roots if root not in allowed})


def worker_files() -> list[Path]:
    return sorted(WORKERS.glob("*.py")) + sorted(FAMILIES.glob("*/*.py"))


def test_detector_finds_server_and_relative_imports(tmp_path):
    path = tmp_path / "w.py"
    path.write_text(
        "import json\nimport numpy\nfrom continuous_learning import errors\nfrom . import x\nimport fastapi\n"
    )
    assert forbidden(path) == [".", "continuous_learning", "fastapi"]


def test_detector_accepts_neighbours(tmp_path):
    (tmp_path / "_protocol.py").write_text("")
    path = tmp_path / "w.py"
    path.write_text("import _protocol\nimport torch\n")
    assert forbidden(path) == []


def test_workers_import_nothing_of_the_server():
    files = worker_files()
    assert WORKERS / "run.py" in files
    offenders = {path.relative_to(SOURCE).as_posix(): names for path in files if (names := forbidden(path))}
    assert not offenders, f"workers must not import the server or its dependencies: {offenders}"
