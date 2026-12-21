"""Check a built package: the wheel, the sdist and a server started from the wheel.

The wheel holds every tracked file of the app, the sdist the files meant for it, and the server answers.

The tests use an editable install, which reads the source folder, so a file the build leaves out (a new
template, script or data file outside the package-data globs) is only seen in the built wheel.

Usage:
    ``python tools/dev/check_package.py wheel dist/continuous_learning-X.Y.Z-py3-none-any.whl``
    ``python tools/dev/check_package.py sdist dist/continuous_learning-X.Y.Z.tar.gz``
    ``python tools/dev/check_package.py serve http://127.0.0.1:PORT`` (a server started from the wheel)
"""

import argparse
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "src/continuous_learning/"
STATIC = re.compile(r"""(?:href|src)="/?(static/[^"?#]+)""")
PAGES = ("/", "/api/i18n/en", "/api/i18n/pt")
WAIT_SECONDS = 60
# tracked files that stay in the repository and out of the sdist (MANIFEST.in)
SDIST_LEFT_OUT = (
    "changes/",
    ".github/",
    ".pre-commit-config.yaml",
    ".editorconfig",
    ".gitignore",
    ".dockerignore",
    "Dockerfile",
    "compose.yaml",
)


class PackageError(Exception):
    """The package is incomplete or the server does not answer; the message says why."""


def missing_files(tracked: Iterable[str], names: Iterable[str]) -> list[str]:
    """List the tracked files of the package that the wheel does not hold.

    Args:
        tracked: repository paths, as ``git ls-files`` gives them.
        names: the entries of the wheel.

    Returns:
        The tracked paths under ``src/continuous_learning/`` with no entry in the wheel, sorted.
    """
    inside = set(names)
    return sorted(
        path for path in tracked if path.startswith(PACKAGE) and path.removeprefix("src/") not in inside
    )


def sdist_problems(tracked: Iterable[str], names: Iterable[str]) -> list[str]:
    """Compare the entries of an sdist with the tracked files.

    Args:
        tracked: repository paths, as ``git ls-files`` gives them.
        names: the entries of the sdist, without the top folder.

    Returns:
        One line per tracked file the sdist should hold and does not, and per left-out file it holds.
    """
    inside = set(names)
    problems = []
    for path in tracked:
        left_out = path.startswith(SDIST_LEFT_OUT)
        if not left_out and path not in inside:
            problems.append(f"misses {path}")
        elif left_out and path in inside:
            problems.append(f"holds {path}")
    return sorted(problems)


def static_paths(html: str) -> list[str]:
    """List the static files a page links to.

    Args:
        html: the page.

    Returns:
        The ``/static/...`` paths of its ``href`` and ``src`` attributes, without the query, in page order.
    """
    return list(dict.fromkeys("/" + path for path in STATIC.findall(html)))


def check_wheel(wheel: Path, root: Path) -> str:
    """Compare a wheel with the tracked files of the package.

    Args:
        wheel: the wheel file.
        root: the repository root.

    Returns:
        A summary line.

    Raises:
        PackageError: when a tracked file is missing from the wheel.
    """
    tracked = subprocess.run(
        ["git", "ls-files", PACKAGE], cwd=root, capture_output=True, text=True, check=True
    ).stdout.split()
    with zipfile.ZipFile(wheel) as archive:
        missing = missing_files(tracked, archive.namelist())
    if missing:
        raise PackageError("the wheel misses " + ", ".join(missing))
    return f"The wheel holds the {len(tracked)} tracked files of the package."


def check_sdist(sdist: Path, root: Path) -> str:
    """Compare an sdist with the tracked files of the repository.

    Args:
        sdist: the ``.tar.gz`` file.
        root: the repository root.

    Returns:
        A summary line.

    Raises:
        PackageError: when a file is missing from the sdist or a repository-only file is in it.
    """
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    with tarfile.open(sdist) as archive:
        names = [name.split("/", 1)[1] for name in archive.getnames() if "/" in name]
    problems = sdist_problems(tracked, names)
    if problems:
        raise PackageError("the sdist " + ", ".join(problems))
    return "The sdist holds the tracked files meant for it and none of the repository-only ones."


def fetch(url: str) -> str:
    """Read a URL of the server.

    Args:
        url: the full URL.

    Returns:
        The body as text.

    Raises:
        PackageError: when the server answers with an error.
    """
    try:
        with urllib.request.urlopen(url, timeout=30) as answer:  # noqa: S310 (a local server of the check)
            return str(answer.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as error:
        raise PackageError(f"{url} answered {error.code}") from error


def wait_for(base: str, seconds: float) -> None:
    """Wait until the server answers its health route.

    Args:
        base: the address of the server.
        seconds: how long to wait.

    Raises:
        PackageError: when it does not answer in time.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            fetch(base + "/api/health")
            return
        except (OSError, PackageError):
            time.sleep(1)
    raise PackageError(f"the server at {base} did not answer")


def check_server(base: str, seconds: float = WAIT_SECONDS) -> str:
    """Request the pages of a running server and every static file the main page links to.

    Args:
        base: the address of the server, without a trailing slash.
        seconds: how long to wait for the server to start.

    Returns:
        A summary line.

    Raises:
        PackageError: when the server does not answer, a page fails or the main page links to no static file.
    """
    wait_for(base, seconds)
    bodies = [fetch(base + page) for page in PAGES]
    files = static_paths(bodies[0])
    if not files:
        raise PackageError("the main page links to no static file")
    for path in files:
        fetch(base + path)
    return f"{len(PAGES)} pages and {len(files)} static files answered."


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser.

    Returns:
        The parser with the ``wheel``, ``sdist`` and ``serve`` subcommands.
    """
    parser = argparse.ArgumentParser(description="Check a built package.")
    commands = parser.add_subparsers(dest="command", required=True)
    wheel = commands.add_parser("wheel", help="compare a wheel with the tracked files")
    wheel.add_argument("path", type=Path)
    sdist = commands.add_parser("sdist", help="compare an sdist with the tracked files")
    sdist.add_argument("path", type=Path)
    serve = commands.add_parser("serve", help="request the pages of a running server")
    serve.add_argument("base")
    return parser


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    """Run the command line.

    Args:
        argv: the arguments; None reads ``sys.argv``.
        root: the repository root.

    Returns:
        0 when the check passes, 1 otherwise.
    """
    args = build_parser().parse_args(argv)
    try:
        if args.command == "wheel":
            print(check_wheel(args.path, root))
        elif args.command == "sdist":
            print(check_sdist(args.path, root))
        else:
            print(check_server(args.base.rstrip("/")))
    except PackageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
