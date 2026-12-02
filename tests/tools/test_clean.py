"""The clean tool (tools/clean.py): removes the caches of the tools and nothing else."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("clean", ROOT / "tools" / "clean.py")
assert SPEC is not None and SPEC.loader is not None
clean = importlib.util.module_from_spec(SPEC)
sys.modules["clean"] = clean
SPEC.loader.exec_module(clean)


def make_repo(root):
    (root / ".pytest_cache").mkdir()
    (root / ".pytest_cache" / "v").write_bytes(b"12345")
    (root / ".mypy_cache" / "3.12").mkdir(parents=True)
    (root / ".coverage").write_bytes(b"123")
    (root / ".coverage.host.1").write_bytes(b"12")
    (root / "src" / "pkg" / "__pycache__").mkdir(parents=True)
    (root / "src" / "pkg" / "__pycache__" / "a.pyc").write_bytes(b"1234")
    (root / "src" / "pkg" / "a.py").write_text("x = 1\n")
    (root / ".venv" / "lib" / "__pycache__").mkdir(parents=True)
    (root / ".venv" / "lib" / "__pycache__" / "b.pyc").write_bytes(b"1")
    (root / "docs").mkdir()
    (root / "docs" / "a.md").write_text("keep")


def test_it_finds_the_caches_of_the_tools_and_skips_the_environments(tmp_path):
    make_repo(tmp_path)
    found = [path.relative_to(tmp_path).as_posix() for path in clean.find_leftovers(tmp_path)]
    assert found == [
        ".coverage",
        ".coverage.host.1",
        ".mypy_cache",
        ".pytest_cache",
        "src/pkg/__pycache__",
    ]


def test_a_dry_run_only_lists(tmp_path, capsys):
    make_repo(tmp_path)
    assert clean.main(["--dry-run"], tmp_path) == 0
    out = capsys.readouterr().out
    assert "would remove .pytest_cache (5 bytes)" in out and out.endswith("would free 14 bytes\n")
    assert (tmp_path / ".pytest_cache").exists()


def test_it_removes_the_caches_and_keeps_everything_else(tmp_path, capsys):
    make_repo(tmp_path)
    assert clean.main([], tmp_path) == 0
    assert capsys.readouterr().out.endswith("freed 14 bytes\n")
    assert not (tmp_path / ".pytest_cache").exists() and not (tmp_path / ".coverage").exists()
    assert not (tmp_path / "src" / "pkg" / "__pycache__").exists()
    assert (tmp_path / "src" / "pkg" / "a.py").exists() and (tmp_path / "docs" / "a.md").exists()
    assert (tmp_path / ".venv" / "lib" / "__pycache__" / "b.pyc").exists()
    assert clean.main([], tmp_path) == 0 and capsys.readouterr().out == "freed 0 bytes\n"


def test_a_missing_path_has_no_size(tmp_path):
    assert clean.size_of(tmp_path / "none") == 0
