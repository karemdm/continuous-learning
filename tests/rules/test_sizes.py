"""Files and functions stay small, and nothing is defined inside a function.

Ceilings, which the test enforces: Python modules at most 800 lines, JavaScript modules 700, CSS files 800,
and functions (Python and JavaScript) 120. The reference sizes are about 600 lines for a Python module, 500
for a JavaScript module and 80 for a function: going a bit over is fine, and a split belongs at a natural
seam, never just to hit a number.

In JavaScript a named function, a class or an arrow function kept in a variable inside another function counts
as nested; only short inline arrow callbacks (up to 15 lines) are allowed there.

``size_allowlist.json`` lists the offenders that exist today. It may only shrink: an entry that no longer
offends must be removed (the test says so), and a new offender is never added to it; split the code instead.
Keys: ``file`` (too long; Python, JavaScript or CSS), ``function`` (``path::name``, too long) and
``nested`` (``path::outer>inner``).
"""

import ast
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "continuous_learning"
ALLOWLIST = Path(__file__).with_name("size_allowlist.json")

PY_FILE, PY_FUNCTION = 800, 120
JS_FILE, JS_FUNCTION = 700, 120
CSS_FILE = 800
JS_CALLBACK = 15  # lines of an inline arrow callback inside a function

NOT_METHODS = {"if", "for", "while", "switch", "catch", "function", "return", "typeof", "with", "super"}
REGEX_AFTER = set("(,=:[!&|?{};+-*%<>~^") | {"return", "typeof", "case", "in", "of", "delete", "void"}
WORD = re.compile(r"[A-Za-z0-9_$]+")

Token = tuple[str, int]


def python_functions(source: str) -> list[tuple[str, int]]:
    """Every function (methods included) with its dotted name and its length in lines."""
    found: list[tuple[str, int]] = []
    stack: list[tuple[ast.AST, list[str]]] = [(ast.parse(source), [])]
    while stack:
        node, names = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                length = (child.end_lineno or child.lineno) - child.lineno + 1
                found.append((".".join([*names, child.name]), length))
                stack.append((child, [*names, child.name]))
            elif isinstance(child, ast.ClassDef):
                stack.append((child, [*names, child.name]))
            else:
                stack.append((child, names))
    return found


def _skip_string(text: str, start: int) -> int:
    quote, i = text[start], start + 1
    while i < len(text) and text[i] not in (quote, "\n"):
        i += 2 if text[i] == "\\" else 1
    return i + 1


def _skip_regex(text: str, start: int) -> int:
    i, in_class = start + 1, False
    while i < len(text) and text[i] != "\n":
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "[":
            in_class = True
        elif text[i] == "]":
            in_class = False
        elif text[i] == "/" and not in_class:
            break
        i += 1
    i += 1
    while i < len(text) and text[i].isalpha():
        i += 1
    return i


def _skip_template(text: str, start: int) -> tuple[int, bool]:
    """The end of a template chunk and whether it stopped at a ``${`` (the expression is tokenized)."""
    i = start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
        elif text.startswith("${", i):
            return i + 2, True
        elif text[i] == "`":
            return i + 1, False
        else:
            i += 1
    return i, False


def js_tokens(text: str) -> list[Token]:
    """Words and punctuation with their line; strings, comments, regex literals and templates are skipped."""
    tokens: list[Token] = []
    templates: list[int] = []  # the brace depth at which each open ``${`` started
    i, line, depth = 0, 1, 0
    while i < len(text):
        ch = text[i]
        previous = tokens[-1][0] if tokens else ";"
        if ch == "\n":
            line += 1
            i += 1
        elif ch in " \t\r":
            i += 1
        elif text.startswith("//", i):
            end = text.find("\n", i)
            i = len(text) if end < 0 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = len(text) if end < 0 else end + 2
            line += text.count("\n", i, end)
            i = end
        elif ch in "'\"":
            i = _skip_string(text, i)
        elif ch == "`" or (ch == "}" and templates and templates[-1] == depth):
            if ch == "}":
                templates.pop()
            end, opened = _skip_template(text, i)
            line += text.count("\n", i, end)
            if opened:
                templates.append(depth)
            i = end
        elif ch == "/" and previous in REGEX_AFTER:
            i = _skip_regex(text, i)
            tokens.append(("regex", line))
        elif WORD.match(text, i):
            match = WORD.match(text, i)
            assert match
            tokens.append((match.group(), line))
            i = match.end()
        elif text.startswith("=>", i):
            tokens.append(("=>", line))
            i += 2
        else:
            depth += (ch == "{") - (ch == "}")
            tokens.append((ch, line))
            i += 1
    return tokens


def _matching(tokens: list[Token], start: int) -> int:
    pairs = {"(": ")", "{": "}"}
    open_, close, depth = tokens[start][0], pairs[tokens[start][0]], 0
    for k in range(start, len(tokens)):
        depth += (tokens[k][0] == open_) - (tokens[k][0] == close)
        if depth == 0:
            return k
    return len(tokens) - 1


def _arrow_name(tokens: list[Token], arrow: int) -> tuple[str, str]:
    """Name and kind of the arrow function whose ``=>`` is at ``arrow``: a stored one or a callback."""
    p = arrow - 1
    if tokens[p][0] == ")":
        depth = 0
        while p >= 0:
            depth += (tokens[p][0] == ")") - (tokens[p][0] == "(")
            if depth == 0:
                break
            p -= 1
    p -= 1
    if tokens[p][0] == "async":
        p -= 1
    if p >= 1 and tokens[p][0] in {"=", ":"} and WORD.fullmatch(tokens[p - 1][0]):
        return tokens[p - 1][0], "stored"
    return "<arrow>", "callback"


def _function_at(tokens: list[Token], k: int) -> tuple[str, str, int] | None:
    """The name, kind and body start of the function or class that begins at token ``k``, if one does."""
    word = tokens[k][0]
    after = tokens[k + 1][0] if k + 1 < len(tokens) else ""
    if word == "function":
        j = k + 2 if after == "*" else k + 1
        name = tokens[j][0] if tokens[j][0] != "(" else "<anonymous>"
        p = j if tokens[j][0] == "(" else j + 1
        close = _matching(tokens, p)
        if close + 1 < len(tokens) and tokens[close + 1][0] == "{":
            return name, "callback" if name == "<anonymous>" else "declaration", close + 1
    elif word == "=>" and after == "{":
        name, kind = _arrow_name(tokens, k)
        return name, kind, k + 1
    elif word == "class":
        j = k + 1
        while j < len(tokens) and tokens[j][0] not in {"{", ";", ")", ",", ":", "="}:
            j += 1
        if j < len(tokens) and tokens[j][0] == "{" and (k == 0 or tokens[k - 1][0] != "."):
            return after, "class", j
    elif (
        WORD.fullmatch(word)
        and word not in NOT_METHODS
        and after == "("
        and k > 0
        and tokens[k - 1][0] in {"{", "}", ";", "async", "static", "get", "set"}
    ):
        close = _matching(tokens, k + 1)
        if close + 1 < len(tokens) and tokens[close + 1][0] == "{":
            return word, "method", close + 1
    return None


def js_functions(text: str) -> list[dict[str, Any]]:
    """The functions and classes with a block body: name, kind, first and last token, and length in lines."""
    tokens = js_tokens(text)
    found: list[dict[str, Any]] = []
    for k in range(len(tokens)):
        head = _function_at(tokens, k)
        if head is None:
            continue
        name, kind, body = head
        end = _matching(tokens, body)
        found.append(
            {"name": name, "kind": kind, "first": k, "last": end, "lines": tokens[end][1] - tokens[k][1] + 1}
        )
    return found


def js_offenders(text: str) -> tuple[list[str], list[str]]:
    """The names of the too long functions and of the nested definitions of one JavaScript file."""
    functions = js_functions(text)
    long: list[str] = []
    nested: list[str] = []
    seen: dict[str, int] = {}
    for item in functions:
        if item["kind"] == "class":
            continue
        if item["lines"] > JS_FUNCTION:
            long.append(_unique(seen, item["name"]))
    for item in functions:
        owners = [
            other
            for other in functions
            if other["kind"] in {"declaration", "stored", "callback", "method"}
            and other["first"] < item["first"] <= other["last"]
        ]
        if not owners:
            continue
        counted = item["kind"] in {"declaration", "stored", "class"} or (
            item["kind"] == "callback" and item["lines"] > JS_CALLBACK
        )
        if counted:
            path = ">".join([*(o["name"] for o in owners), item["name"]])
            nested.append(_unique(seen, path))
    return sorted(long), sorted(nested)


def _unique(seen: dict[str, int], name: str) -> str:
    seen[name] = seen.get(name, 0) + 1
    return name if seen[name] == 1 else f"{name}#{seen[name]}"


def offenders() -> dict[str, set[str]]:
    """What exceeds the limits today, keyed like the allow-list."""
    found: dict[str, set[str]] = {"file": set(), "function": set(), "nested": set()}
    for path in sorted(SOURCE.rglob("*.py")):
        relative = path.relative_to(SOURCE).as_posix()
        text = path.read_text(encoding="utf-8")
        if len(text.splitlines()) > PY_FILE:
            found["file"].add(relative)
        counts: dict[str, int] = {}
        for name, length in python_functions(text):
            if length > PY_FUNCTION:
                found["function"].add(f"{relative}::{_unique(counts, name)}")
    for path in sorted(SOURCE.rglob("*.js")):
        relative = path.relative_to(SOURCE).as_posix()
        text = path.read_text(encoding="utf-8")
        if len(text.splitlines()) > JS_FILE:
            found["file"].add(relative)
        long, nested = js_offenders(text)
        found["function"].update(f"{relative}::{name}" for name in long)
        found["nested"].update(f"{relative}::{name}" for name in nested)
    for path in sorted(SOURCE.rglob("*.css")):
        if len(path.read_text(encoding="utf-8").splitlines()) > CSS_FILE:
            found["file"].add(path.relative_to(SOURCE).as_posix())
    return found


def test_python_function_lengths_are_measured():
    names = dict(
        python_functions(
            "class A:\n    def m(self):\n        x = 1\n        return x\n\ndef f():\n    pass\n"
        )
    )
    assert names == {"A.m": 3, "f": 2}


def test_js_detector_measures_and_finds_nested_definitions():
    text = (
        "const a = 'x // y';\n"
        "function outer(items) {\n"
        "  const inner = (v) => {\n    return v;\n  };\n"
        "  function helper() {\n    return `${items.map((i) => { return i; })} /`;\n  }\n"
        "  return items.map((i) => { return inner(i) / 2; });\n"
        "}\n"
    )
    long, nested = js_offenders(text)
    assert long == []
    assert nested == ["outer>helper", "outer>inner"]


def test_js_detector_flags_a_long_function_and_a_long_callback():
    body = "".join(f"  x += {n};\n" for n in range(JS_FUNCTION))
    long, nested = js_offenders(f"function big() {{\n{body}}}\n")
    assert long == ["big"]
    assert nested == []
    lines = "".join(f"    y += {n};\n" for n in range(JS_CALLBACK))
    _, nested = js_offenders(f"function f() {{\n  go(() => {{\n{lines}  }});\n}}\n")
    assert nested == ["f><arrow>"]


def test_js_detector_ignores_strings_comments_regex_and_control_flow():
    lines = [
        "function f(a) {",
        "  // function g() {",
        "  if (a) { return /\\{/.test('}'); }",
        '  return "function h() {";',
        "}",
    ]
    text = "\n".join(lines) + "\n"
    assert js_offenders(text) == ([], [])


def test_the_allow_list_only_shrinks():
    allowed = json.loads(ALLOWLIST.read_text(encoding="utf-8"))
    found = offenders()
    problems: list[str] = []
    for key in ("file", "function", "nested"):
        new = sorted(found[key] - set(allowed[key]))
        fixed = sorted(set(allowed[key]) - found[key])
        if new:
            problems.append(f"{key}: over the limit and not allowed (split it): {new}")
        if fixed:
            problems.append(f"{key}: now within the limits, remove from size_allowlist.json: {fixed}")
        if allowed[key] != sorted(allowed[key]):
            problems.append(f"{key}: keep the list sorted")
    assert not problems, "\n".join(problems)
