"""Comments and docstrings say what the code does, never which issue changed it.

The history of a change lives in its commit and its pull request. A comment or docstring in
``src`` or ``tests`` fails here when it cites an issue: a hash followed by a number of two to five
digits, or the word issue before a hash. Only comments and docstrings are read, so a colour or an
address in the code is never a citation. In a comment, a hex colour with letters, a grey written with
one digit repeated (three or six times), an HTML entity and an address such as ``#/projects`` never
match.
"""

import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = (ROOT / "src", ROOT / "tests")
SUFFIXES = {".py", ".js", ".css", ".html"}
# tokens that never end a statement: comments, blank lines and the indentation around them
SKIPPED = {tokenize.COMMENT, tokenize.NL, tokenize.INDENT, tokenize.DEDENT}

CITATION = re.compile(r"[Ii]ssues? ?#\d|(?<![\w&#])#(?!(\d)\1\1(?:\1\1\1)?(?![\w-]))\d{2,5}(?![\w-])")
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
HTML_COMMENT = re.compile(r"<!--.*?-->|\{#.*?#\}", re.S)
# A string literal (to its closing quote, or the end of an unclosed one) or a comment, whichever opens first.
SCRIPT_PART = re.compile(
    r"""'(?:\\.?|[^'\\])*(?:'|\Z)|"(?:\\.?|[^"\\])*(?:"|\Z)|`(?:\\.?|[^`\\])*(?:`|\Z)"""
    r"|(?P<comment>//[^\n]*|/\*.*?(?:\*/|\Z))",
    re.S,
)


def _python_comments(text: str) -> list[str]:
    """The comments of a module and its strings that stand alone as a statement (the docstrings).

    One tokenize pass: a string is a statement when a new line (or the start) comes before it and after it.
    """
    found: list[str] = []
    after_line = True
    pending: str | None = None
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type in SKIPPED:
            if token.type == tokenize.COMMENT:
                found.append(token.string)
            continue
        if pending is not None and token.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            found.append(pending)
        pending = token.string if after_line and token.type == tokenize.STRING else None
        after_line = token.type == tokenize.NEWLINE
    return found


def _script_comments(text: str) -> list[str]:
    """The ``//`` and ``/* */`` comments of a script, outside its string literals."""
    return [found.group("comment") for found in SCRIPT_PART.finditer(text) if found.group("comment")]


def comments(path: Path) -> list[str]:
    """The comments and docstrings of a source file."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        return _python_comments(text)
    if path.suffix == ".js":
        return _script_comments(text)
    if path.suffix == ".css":
        return BLOCK_COMMENT.findall(text)
    return HTML_COMMENT.findall(text)


def citations(path: Path) -> list[str]:
    """Each comment line of ``path`` that cites an issue number."""
    return [
        line.strip() for comment in comments(path) for line in comment.splitlines() if CITATION.search(line)
    ]


def test_the_pattern_finds_citations_and_leaves_colours_and_anchors():
    for cited in ("issue #1148: a note", "(#1358)", "issues #12 and #34", "Issue #7", "(#344 1.4)"):
        assert CITATION.search(cited), cited
    for plain in (
        '"#000"',
        "#333333",
        "#fff",
        "#1e1e1e",
        "#/projects",
        "&#8230;",
        "geometry issues",
        "#1-a",
        "color #12ab34",
    ):
        assert not CITATION.search(plain), plain


def test_no_comment_or_docstring_cites_an_issue_number():
    found = {
        path.relative_to(ROOT).as_posix(): lines
        for folder in FOLDERS
        for path in sorted(folder.rglob("*"))
        if path.suffix in SUFFIXES and "node_modules" not in path.parts and (lines := citations(path))
    }
    assert not found, (
        f"say what the code does, without issue numbers (the history goes in the commit): {found}"
    )
