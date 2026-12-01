"""The changelog fragments tool (tools/changelog.py)."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("changelog", ROOT / "tools" / "changelog.py")
assert SPEC is not None and SPEC.loader is not None
changelog = importlib.util.module_from_spec(SPEC)
sys.modules["changelog"] = changelog
SPEC.loader.exec_module(changelog)

BASE = "# Changelog\n\nIntro.\n\n## Unreleased\n\n## 0.2.1 - 2026-11-30\n\n- Old entry.\n"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "changes").mkdir()
    (tmp_path / "CHANGELOG.md").write_text(BASE, encoding="utf-8")
    return tmp_path


def fragment(repo, name, text):
    (repo / "changes" / name).write_text(text, encoding="utf-8")


def test_fragments_are_ordered_by_issue_descending_and_readme_is_ignored(repo):
    fragment(repo, "9-a.md", "- nine\n")
    fragment(repo, "120-b.md", "- one twenty\n")
    fragment(repo, "zeta.md", "- zeta\n")
    fragment(repo, "alpha.md", "- alpha\n")
    fragment(repo, "README.md", "not an entry\n")
    names = [path.name for path in changelog.fragment_files(repo / "changes")]
    assert names == ["120-b.md", "9-a.md", "alpha.md", "zeta.md"]


def test_a_missing_folder_has_no_fragments(tmp_path):
    assert changelog.fragment_files(tmp_path / "changes") == []


def test_release_inserts_the_version_and_deletes_the_fragments(repo):
    fragment(repo, "5-a.md", "- five\n  wrapped\n")
    fragment(repo, "7-b.md", "- seven\n")
    assert changelog.main(["release", "0.3.0", "--date", "2026-12-01"], repo) == 0
    text = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## Unreleased\n\n## 0.3.0 - 2026-12-01\n\n- seven\n- five\n  wrapped\n\n## 0.2.1" in text
    assert list((repo / "changes").iterdir()) == []


def test_release_defaults_to_today(repo, capsys):
    fragment(repo, "5-a.md", "- five\n")
    assert changelog.main(["release", "0.3.0"], repo) == 0
    assert "Released 1 entries as 0.3.0 - " in capsys.readouterr().out


def test_release_moves_the_bullets_written_under_unreleased(repo):
    (repo / "CHANGELOG.md").write_text(BASE.replace("## Unreleased\n", "## Unreleased\n\n- direct\n"))
    fragment(repo, "5-a.md", "- five\n")
    assert changelog.main(["release", "0.3.0", "--date", "2026-12-01"], repo) == 0
    text = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## Unreleased\n\n## 0.3.0 - 2026-12-01\n\n- direct\n- five\n\n## 0.2.1" in text


def test_release_with_only_direct_bullets_works(repo):
    (repo / "CHANGELOG.md").write_text(BASE.replace("## Unreleased\n", "## Unreleased\n\n- direct\n"))
    assert changelog.main(["release", "0.3.0", "--date", "2026-12-01"], repo) == 0
    assert "## 0.3.0 - 2026-12-01\n\n- direct\n" in (repo / "CHANGELOG.md").read_text(encoding="utf-8")


def test_release_without_entries_is_refused(repo, capsys):
    assert changelog.main(["release", "0.3.0"], repo) == 1
    assert "no entries" in capsys.readouterr().err
    assert (repo / "CHANGELOG.md").read_text(encoding="utf-8") == BASE


def test_release_of_an_existing_version_is_refused(repo, capsys):
    fragment(repo, "5-a.md", "- five\n")
    assert changelog.main(["release", "0.2.1"], repo) == 1
    assert "already exists" in capsys.readouterr().err
    assert (repo / "changes" / "5-a.md").exists()


def test_release_without_the_unreleased_heading_is_refused(repo, capsys):
    (repo / "CHANGELOG.md").write_text("# Changelog\n")
    fragment(repo, "5-a.md", "- five\n")
    assert changelog.main(["release", "0.3.0"], repo) == 1
    assert "no '## Unreleased'" in capsys.readouterr().err


def test_release_at_the_end_of_the_file_works(repo):
    (repo / "CHANGELOG.md").write_text("# Changelog\n\n## Unreleased\n")
    fragment(repo, "5-a.md", "- five\n")
    assert changelog.main(["release", "0.3.0", "--date", "2026-12-01"], repo) == 0
    text = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text == "# Changelog\n\n## Unreleased\n\n## 0.3.0 - 2026-12-01\n\n- five\n"


@pytest.mark.parametrize("version", ["1.2", "v1.2.3", "1.2.3-rc1", "x"])
def test_a_malformed_version_is_refused(repo, capsys, version):
    fragment(repo, "5-a.md", "- five\n")
    assert changelog.main(["release", version], repo) == 1
    assert "X.Y.Z" in capsys.readouterr().err


def test_a_malformed_date_is_refused(repo, capsys):
    fragment(repo, "5-a.md", "- five\n")
    assert changelog.main(["release", "0.3.0", "--date", "1/12/2026"], repo) == 1
    assert "YYYY-MM-DD" in capsys.readouterr().err


def test_a_fragment_that_is_not_a_bullet_is_refused(repo, capsys):
    fragment(repo, "5-a.md", "five\n")
    assert changelog.main(["release", "0.3.0"], repo) == 1
    assert "5-a.md" in capsys.readouterr().err
    assert (repo / "CHANGELOG.md").read_text(encoding="utf-8") == BASE


def test_check_validates_every_fragment(repo, capsys):
    fragment(repo, "5-a.md", "- five\n")
    assert changelog.main(["check"], repo) == 0
    assert "1 fragments are valid" in capsys.readouterr().out
    fragment(repo, "6-b.md", "\n")
    assert changelog.main(["check"], repo) == 1
    assert "empty" in capsys.readouterr().err


def test_preview_prints_the_entries_in_release_order(repo, capsys):
    fragment(repo, "5-a.md", "- five\n")
    fragment(repo, "7-b.md", "- seven\n")
    assert changelog.main(["preview"], repo) == 0
    assert capsys.readouterr().out == "- seven\n- five\n"


def test_preview_without_entries_says_so(repo, capsys):
    assert changelog.main(["preview"], repo) == 0
    assert "No entries" in capsys.readouterr().out


def test_the_repository_fragments_are_valid():
    assert changelog.main(["check"]) == 0
