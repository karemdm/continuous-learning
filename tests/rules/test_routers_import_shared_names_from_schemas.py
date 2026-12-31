"""A router of ``web/api`` takes the shared shapes from ``schemas``, ``job_schemas`` and ``deps``.

Importing a name from another router loads that router and ties the two together. The pairs below are the
ones that still do it; the list only shrinks.
"""

import ast
import re
from pathlib import Path

API = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web" / "api"
ROUTER_MODULE = re.compile(r"continuous_learning\.web\.api\.[a-z_]+\.([a-z_]+_api)")
ALLOWED = {
    ("imports/boxes_import_api.py", "labeled_import_api"),
    ("imports/examples_api.py", "projects_api"),
    ("imports/masks_import_api.py", "labeled_import_api"),
    ("imports/shapes_import_api.py", "boxes_import_api"),
    ("imports/shapes_import_api.py", "labeled_import_api"),
    ("labels/geometry_settings_api.py", "geometry_issues_api"),
    ("models/models_api.py", "learn_api"),
    ("projects/cards_api.py", "projects_api"),
    ("projects/cards_api.py", "types_api"),
    ("projects/task_edits_api.py", "tasks_api"),
    ("projects/tasks_api.py", "images_import_api"),
    ("projects/types_api.py", "projects_api"),
}


def router_imports() -> set[tuple[str, str]]:
    """Give each router file of ``web/api`` with the router modules it imports from.

    Returns:
        The ``(file, module)`` pairs, the file relative to ``web/api``.
    """
    found: set[tuple[str, str]] = set()
    for path in API.rglob("*_api.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                match = ROUTER_MODULE.fullmatch(node.module)
                if match:
                    found.add((path.relative_to(API).as_posix(), match.group(1)))
    return found


def test_no_new_router_imports_from_another_router() -> None:
    """The shared names live in ``schemas``, ``job_schemas`` and ``deps``; only the listed pairs remain."""
    assert router_imports() - ALLOWED == set()


def test_the_list_holds_only_pairs_that_still_exist() -> None:
    """A pair that was fixed leaves the list."""
    assert ALLOWED - router_imports() == set()
