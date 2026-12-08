"""Remove what the development tools leave inside the repository: their caches and build folders.

Everything removed is rebuilt by the next run of the tool that made it. Source, tests, docs, ``.venv`` and the
workspace of the app are never touched. A temporary environment or download belongs in a temp directory
outside the repository (see CONTRIBUTING.md), so it is not listed here.

Usage: ``python tools/dev/clean.py`` removes and says how much it freed; ``python tools/dev/clean.py
--dry-run`` only
lists.
"""

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = (".pytest_cache", ".mypy_cache", ".ruff_cache", "htmlcov", "build", "dist")
FILES = (".coverage", "coverage.xml")
# Folders that are never searched for ``__pycache__`` (their content is not ours).
SKIP = {".git", ".venv", "venv", "node_modules"}


def size_of(path: Path) -> int:
    """Add up the size of a file or of the files of a folder.

    Args:
        path: the file or folder.

    Returns:
        The bytes (0 when it does not exist).
    """
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.is_dir() else 0


def find_leftovers(root: Path) -> list[Path]:
    """List what the tools left under a repository.

    Args:
        root: the repository folder.

    Returns:
        The tool folders and files at the top, the coverage data files (``.coverage.*``) and every
        ``__pycache__`` folder outside the environments, in name order.
    """
    found = [root / name for name in (*FOLDERS, *FILES) if (root / name).exists()]
    found += sorted(root.glob(".coverage.*"))
    stack = [root]
    while stack:
        folder = stack.pop()
        for child in folder.iterdir():
            if not child.is_dir() or child.name in SKIP:
                continue
            if child.name == "__pycache__":
                found.append(child)
            else:
                stack.append(child)
    return sorted(set(found))


def remove(path: Path) -> None:
    """Delete a file or a folder.

    Args:
        path: what to delete.
    """
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    """Run the tool.

    Args:
        argv: the command line without the program name; None reads ``sys.argv``.
        root: the repository folder.

    Returns:
        0.
    """
    parser = argparse.ArgumentParser(description="Remove the caches the development tools leave behind.")
    parser.add_argument("--dry-run", action="store_true", help="only list what would be removed")
    arguments = parser.parse_args(argv)
    total = 0
    for path in find_leftovers(root):
        size = size_of(path)
        total += size
        print(f"{'would remove' if arguments.dry_run else 'removed'} {path.relative_to(root)} ({size} bytes)")
        if not arguments.dry_run:
            remove(path)
    print(f"{'would free' if arguments.dry_run else 'freed'} {total} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
