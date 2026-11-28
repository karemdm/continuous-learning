"""The core never imports the heavy ML packages.

``torch``, ``timm``, ``sklearn``, ``cv2`` and ``onnxruntime`` are imported only by the workers under
``continuous_learning/ml/workers/``, which run in the separate ML environment (extras ``ml`` and ``onnx``).
Everything else must work with the light install.
"""

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "continuous_learning"
HEAVY = {"torch", "torchvision", "timm", "sklearn", "cv2", "onnxruntime"}
WORKERS_FOLDER = ("ml", "workers")


def heavy_imports(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        found.extend(name for name in names if name.split(".")[0] in HEAVY)
    return sorted(found)


def is_worker(relative: Path) -> bool:
    return relative.parts[:2] == WORKERS_FOLDER


def test_detector_finds_heavy_imports():
    tree = ast.parse("import torch.nn\nfrom sklearn.cluster import KMeans\nimport numpy\n")
    assert heavy_imports(tree) == ["sklearn.cluster", "torch.nn"]


def test_only_ml_workers_may_import_heavy_packages():
    assert is_worker(Path("ml/workers/train.py"))
    assert not is_worker(Path("ml/model.py"))
    assert not is_worker(Path("cli.py"))


def test_core_modules_do_not_import_heavy_packages():
    offenders = {
        relative.as_posix(): names
        for path in sorted(SOURCE.rglob("*.py"))
        if not is_worker(relative := path.relative_to(SOURCE))
        and (names := heavy_imports(ast.parse(path.read_text(encoding="utf-8"))))
    }
    assert not offenders, f"heavy imports outside ml/workers: {offenders}"
