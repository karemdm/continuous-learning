"""Icons come from one set, at the sizes of the token scale and with one stroke (#1174, #1176).

A rule that sizes an icon names a token (--icon-xs ... --icon-empty) instead of its own rem or px value,
no icon draws a dot as a zero-length line (it is far lighter than the lines of the set), and a close button
carries the "close" icon, not the "×" character.
"""

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web"
CSS = WEB / "static" / "css"
SIZE = re.compile(r"\.icon[^{}]*\{[^}]*\binline-size:\s*([^;]+);")
# a mark that is not an icon of the scale: the person mark in its 9 px dot; a size in em follows the text
ALLOWED = {"7px", "1em", "var(--person-glyph-size)"}


def test_every_icon_size_is_a_token():
    found = []
    for path in sorted(CSS.glob("*.css")):
        for value in SIZE.findall(path.read_text(encoding="utf-8")):
            value = value.strip()
            if not value.startswith("var(--icon-") and value not in ALLOWED:
                found.append(f"{path.name}: {value}")
    assert not found, f"icon sizes outside the scale: {found}"


def test_the_scale_is_in_the_tokens():
    tokens = (CSS / "tokens.css").read_text(encoding="utf-8")
    for size in ("xs", "sm", "md", "lg", "xl", "empty", "stroke"):
        assert f"--icon-{size}:" in tokens


def test_no_icon_draws_a_dot_as_a_zero_length_line():
    icons = (WEB / "static" / "js" / "shell" / "icons.js").read_text(encoding="utf-8")
    template = (WEB / "templates" / "_icons.html").read_text(encoding="utf-8")
    for name in ("more", "grip"):
        line = next(text for text in icons.splitlines() if text.strip().startswith(f"{name}:"))
        assert "h.01" not in line
    more = template[template.index('name == "more"') :]
    assert "h.01" not in more[: more.index("{%- elif")]


def test_close_buttons_use_the_icon_not_the_multiplication_sign():
    for name in ("shell/dialog.js", "shell/toast.js", "components/class-filter.js"):
        text = (WEB / "static" / "js" / name).read_text(encoding="utf-8")
        assert '"×"' not in text, name
        assert 'icon("close")' in text, name
