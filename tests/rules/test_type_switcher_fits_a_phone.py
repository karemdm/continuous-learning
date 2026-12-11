"""Four annotation types fit the top bar of a phone: sized by their text, wrapping not widening (#1196)."""

from pathlib import Path

CSS = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "continuous_learning"
    / "web"
    / "static"
    / "css"
    / "shell.css"
)


def _phone_rule(start: str) -> str:
    text = CSS.read_text(encoding="utf-8")
    phone = text[text.index("@media (max-width: 767px)") :]
    return next(row for row in phone.splitlines() if row.strip().startswith(start))


def test_the_phone_switcher_wraps_and_its_buttons_are_sized_by_their_text():
    assert "flex-wrap: wrap" in _phone_rule(".topbar-type .type-switcher {")
    button = _phone_rule(".topbar-type .type-switcher > button {")
    assert "flex: 1 1 auto" in button and "flex: 1 1 0" not in button and "var(--text-sm)" in button
