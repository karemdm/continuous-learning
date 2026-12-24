"""Collect the changelog entries kept as fragments in ``changes/`` and release them into CHANGELOG.md.

Every pull request adds one file ``changes/<issue>-<short-slug>.md`` holding its changelog entry (a Markdown
bullet starting with ``- ``, which may wrap over several lines), so two pull requests never edit the same
lines. A release moves the entries under a new ``## X.Y.Z - date`` heading and deletes the fragments.

Usage:
    ``python tools/dev/changelog.py preview``
    ``python tools/dev/changelog.py check``
    ``python tools/dev/changelog.py release X.Y.Z [--date YYYY-MM-DD]``
    ``python tools/dev/changelog.py notes X.Y.Z`` (the section of a released version, for the release notes)
"""

import argparse
import datetime
import io
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[2]
FRAGMENTS = "changes"
CHANGELOG = "CHANGELOG.md"
UNRELEASED = "## Unreleased"
VERSION = re.compile(r"\d+\.\d+\.\d+")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
NUMBER = re.compile(r"(\d+)-")
NOTES_LIMIT = 120_000  # a GitHub release body holds at most 125,000 characters


class ChangelogError(Exception):
    """A fragment or the changelog cannot be used; the message says why."""


def sort_key(path: Path) -> tuple[int, int, str]:
    """Give the sort key of a fragment: issue number descending, then unnumbered ones by name.

    Args:
        path: a fragment file.

    Returns:
        A tuple that sorts numbered fragments first (largest number first), then the others by name.
    """
    found = NUMBER.match(path.name)
    if found is None:
        return (1, 0, path.name)
    return (0, -int(found.group(1)), path.name)


def fragment_files(folder: Path) -> list[Path]:
    """List the fragment files, ignoring README.md.

    Args:
        folder: the ``changes`` folder.

    Returns:
        The ``*.md`` files in the folder, ordered by issue number descending; fragments without a numeric
        prefix come last, by name. Empty when the folder does not exist.
    """
    if not folder.is_dir():
        return []
    files = [path for path in folder.glob("*.md") if path.name.lower() != "readme.md"]
    return sorted(files, key=sort_key)


def read_entries(folder: Path) -> list[str]:
    """Read every fragment and put the user-facing entries before the internal ones.

    Args:
        folder: the ``changes`` folder.

    Returns:
        The entries in release order: those not starting with ``- Internal:`` or ``- CI:`` first, then the
        ``- Internal:`` ones, then the ``- CI:`` ones, each group keeping the fragment order.

    Raises:
        ChangelogError: when a fragment is empty or does not start with ``- ``.
    """
    entries = [read_entry(path) for path in fragment_files(folder)]
    return sorted(entries, key=lambda entry: (entry.startswith("- CI:"), entry.startswith("- Internal:")))


def read_entry(path: Path) -> str:
    """Read and validate one fragment.

    Args:
        path: a fragment file.

    Returns:
        The entry, without surrounding blank lines.

    Raises:
        ChangelogError: when the fragment is empty or does not start with ``- ``.
    """
    entry = path.read_text(encoding="utf-8").strip()
    if not entry:
        raise ChangelogError(f"{path.name}: the fragment is empty")
    if not entry.startswith("- "):
        raise ChangelogError(f"{path.name}: the entry must start with '- '")
    return entry


def release_text(text: str, version: str, day: str, entries: Sequence[str]) -> str:
    """Insert a version below ``## Unreleased`` in the changelog text.

    Args:
        text: the content of CHANGELOG.md.
        version: the version, ``X.Y.Z``.
        day: the release date, ``YYYY-MM-DD``.
        entries: the fragment entries, in release order.

    Returns:
        The new content: ``## Unreleased`` stays (empty) and the new version holds the bullets that were
        written under it, then the fragment entries.

    Raises:
        ChangelogError: when the version exists, ``## Unreleased`` is missing, or there is nothing to release.
    """
    if re.search(rf"^## {re.escape(version)}\b", text, flags=re.MULTILINE):
        raise ChangelogError(f"version {version} already exists in {CHANGELOG}")
    lines = text.split("\n")
    if UNRELEASED not in lines:
        raise ChangelogError(f"{CHANGELOG} has no '{UNRELEASED}' heading")
    start = lines.index(UNRELEASED) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    written = "\n".join(lines[start:end]).strip()
    blocks = ([written] if written else []) + list(entries)
    if not blocks:
        raise ChangelogError("there are no entries to release")
    section = ["", f"## {version} - {day}", "", "\n".join(blocks), ""]
    return "\n".join([*lines[:start], *section, *lines[end:]])


def release(root: Path, version: str, day: str) -> int:
    """Release the fragments into the changelog and delete them.

    Args:
        root: the repository root.
        version: the version, ``X.Y.Z``.
        day: the release date, ``YYYY-MM-DD``.

    Returns:
        The number of fragments released.

    Raises:
        ChangelogError: when the version or date is malformed, or the release is refused.
    """
    if not VERSION.fullmatch(version):
        raise ChangelogError(f"the version must look like X.Y.Z, not '{version}'")
    if not DATE.fullmatch(day):
        raise ChangelogError(f"the date must look like YYYY-MM-DD, not '{day}'")
    files = fragment_files(root / FRAGMENTS)
    entries = read_entries(root / FRAGMENTS)
    path = root / CHANGELOG
    path.write_text(release_text(path.read_text(encoding="utf-8"), version, day, entries), encoding="utf-8")
    for fragment in files:
        fragment.unlink()
    return len(files)


def section(text: str, version: str) -> str:
    """Give the entries of one released version of the changelog.

    Args:
        text: the content of CHANGELOG.md.
        version: the version, ``X.Y.Z``.

    Returns:
        The text between the ``## X.Y.Z`` heading and the next ``## `` heading, without blank lines around.

    Raises:
        ChangelogError: when the version has no section or the section is empty.
    """
    lines = text.split("\n")
    heading = re.compile(rf"^## {re.escape(version)}(?: - |$)")
    start = next((i + 1 for i, line in enumerate(lines) if heading.match(line)), None)
    if start is None:
        raise ChangelogError(f"{CHANGELOG} has no section for {version}")
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    body = "\n".join(lines[start:end]).strip()
    if not body:
        raise ChangelogError(f"the section of {version} in {CHANGELOG} is empty")
    return body


def release_notes(body: str, limit: int = NOTES_LIMIT) -> str:
    """Fit the entries of a version into the body of a GitHub release.

    Args:
        body: the entries of the version, as :func:`section` gives them.
        limit: the most characters the notes may have.

    Returns:
        The body unchanged when it fits; otherwise the first whole entries and a line saying how many more
        are in CHANGELOG.md.
    """
    if len(body) <= limit:
        return body
    entries = body.split("\n- ")
    kept: list[str] = []
    size = 0
    for entry in entries:
        if size + len(entry) + 3 > limit - 200:
            break
        kept.append(entry)
        size += len(entry) + 3
    rest = len(entries) - len(kept)
    return "\n- ".join(kept) + f"\n\n...and {rest} more: see CHANGELOG.md of this release."


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser.

    Returns:
        The parser with the ``preview``, ``check``, ``release`` and ``notes`` subcommands.
    """
    parser = argparse.ArgumentParser(description="Changelog fragments in changes/.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preview", help="print the entries that would be released")
    commands.add_parser("check", help="validate every fragment")
    release_parser = commands.add_parser("release", help="move the fragments into CHANGELOG.md")
    release_parser.add_argument("version", help="X.Y.Z")
    release_parser.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    notes_parser = commands.add_parser("notes", help="print the CHANGELOG.md section of a released version")
    notes_parser.add_argument("version", help="X.Y.Z")
    return parser


def run(args: argparse.Namespace, root: Path) -> str:
    """Run one subcommand.

    Args:
        args: the parsed arguments.
        root: the repository root.

    Returns:
        The message to print.

    Raises:
        ChangelogError: when the command is refused.
    """
    if args.command == "release":
        day = args.date or datetime.date.today().isoformat()
        count = release(root, args.version, day)
        return f"Released {count} entries as {args.version} - {day}."
    if args.command == "notes":
        return release_notes(section((root / CHANGELOG).read_text(encoding="utf-8"), args.version))
    entries = read_entries(root / FRAGMENTS)
    if args.command == "check":
        return f"{len(entries)} fragments are valid."
    return "\n".join(entries) if entries else "No entries to release."


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    """Run the command line.

    Args:
        argv: the arguments; None reads ``sys.argv``.
        root: the repository root.

    Returns:
        0 on success, 1 when a fragment or the release is refused.
    """
    args = build_parser().parse_args(argv)
    # redirected output is not in the console code page on Windows
    cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8")
    try:
        print(run(args, root))
    except ChangelogError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
