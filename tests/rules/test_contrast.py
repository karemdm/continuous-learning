"""The colours of the interface meet WCAG 2.x AA contrast in BOTH themes.

``tokens.css`` is parsed (``--name: light-dark(#light, #dark)`` or a plain ``#rrggbb``) and every pair that is
drawn together is measured:

- text on its backgrounds: at least 4.5:1;
- large text, icons, focus rings, control borders and the 12 class colours: at least 3:1.

A new colour token is added to ``TEXT_PAIRS`` or ``UI_PAIRS`` here, or the last test fails.
"""

import re
from pathlib import Path

import pytest

from continuous_learning.classes import PALETTE

TOKENS = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "continuous_learning"
    / "web"
    / "static"
    / "css"
    / "tokens.css"
)
LIGHT_DARK = re.compile(r"--([\w-]+):\s*light-dark\(\s*(#[0-9a-fA-F]{6})\s*,\s*(#[0-9a-fA-F]{6})\s*\)")
PLAIN = re.compile(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})\s*;")
AREAS = ("projects", "data", "label", "learn", "review", "evolve", "neutral")
SEMANTIC = ("ok", "warn", "danger")
SURFACES = ("bg", "surface", "surface-2")


def parse_tokens() -> dict[str, tuple[str, str]]:
    """Read the colour tokens: name -> (light, dark)."""
    css = re.sub(r"/\*.*?\*/", "", TOKENS.read_text(encoding="utf-8"), flags=re.S)
    colours = {name: (light, dark) for name, light, dark in LIGHT_DARK.findall(css)}
    for name, value in PLAIN.findall(css):
        colours.setdefault(name, (value, value))
    return colours


COLOURS = parse_tokens()


def luminance(colour: str) -> float:
    """Relative luminance of ``#rrggbb`` (WCAG 2.x)."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def ratio(first: str, second: str) -> float:
    """Contrast ratio of two colours."""
    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def pairs(spec: list[tuple[str, str]], theme: int) -> list[tuple[str, str, str, str]]:
    """Resolve (foreground token, background token) to colours in one theme (0 light, 1 dark)."""
    return [(fg, bg, COLOURS[fg][theme], COLOURS[bg][theme]) for fg, bg in spec]


# (foreground, background) drawn together as text: 4.5:1
TEXT_PAIRS: list[tuple[str, str]] = (
    [(fg, bg) for fg in ("text", "muted") for bg in SURFACES]
    + [("text", f"area-{area}-soft") for area in AREAS]
    + [("muted", "area-projects-soft")]
    + [
        (f"area-{area}", bg) for area in AREAS for bg in (*SURFACES, f"area-{area}-soft")
    ]  # titles, links, icons
    + [("on-accent", f"area-{area}") for area in AREAS]  # primary button
    + [("on-accent", "danger")]
    + [("danger", "area-projects-soft")]  # a field error inside the add-class form
    + [(name, bg) for name in SEMANTIC for bg in ("bg", "surface", f"{name}-soft")]  # status chips and text
    + [("text", f"{name}-soft") for name in SEMANTIC]
)
# drawn as UI parts, large text or non-text: 3:1
UI_PAIRS: list[tuple[str, str]] = (
    [("focus", bg) for bg in SURFACES]
    + [("control-border", bg) for bg in SURFACES]
    + [(f"class-{n}", bg) for n in range(1, len(PALETTE) + 1) for bg in ("bg", "surface")]
    + [(f"area-{area}", f"area-{area}-soft") for area in AREAS]  # nav marker next to a soft fill
    + [(name, f"{name}-soft") for name in SEMANTIC]
)


@pytest.mark.parametrize("theme", [0, 1], ids=["light", "dark"])
def test_text_pairs_have_at_least_4_5_to_1(theme):
    low = [(fg, bg, round(ratio(a, b), 2)) for fg, bg, a, b in pairs(TEXT_PAIRS, theme) if ratio(a, b) < 4.5]
    assert not low, f"below 4.5:1: {low}"


@pytest.mark.parametrize("theme", [0, 1], ids=["light", "dark"])
def test_ui_pairs_have_at_least_3_to_1(theme):
    low = [(fg, bg, round(ratio(a, b), 2)) for fg, bg, a, b in pairs(UI_PAIRS, theme) if ratio(a, b) < 3]
    assert not low, f"below 3:1: {low}"


def mix(foreground: str, background: str, share: float) -> str:
    """The colour ``color-mix(in srgb, foreground share%, background)`` gives."""
    channels = [
        round(int(foreground[i : i + 2], 16) * share + int(background[i : i + 2], 16) * (1 - share))
        for i in (1, 3, 5)
    ]
    return "#" + "".join(f"{channel:02x}" for channel in channels)


@pytest.mark.parametrize("theme", [0, 1], ids=["light", "dark"])
@pytest.mark.parametrize("share", [0.10, 0.14], ids=["class-row-10", "class-chip-14"])
def test_text_stays_readable_on_a_tint_of_every_class_colour(theme, share):
    # projects.css tints a class row (10%) and a class chip (14%) with the class colour; the text is --text
    text, surface = COLOURS["text"][theme], COLOURS["surface"][theme]
    low = [
        (f"class-{n}", round(ratio(text, mix(COLOURS[f"class-{n}"][0], surface, share)), 2))
        for n in range(1, len(PALETTE) + 1)
        if ratio(text, mix(COLOURS[f"class-{n}"][0], surface, share)) < 4.5
    ]
    assert not low, f"below 4.5:1: {low}"


def test_the_class_tokens_are_the_palette_of_the_classes():
    classes = [COLOURS[f"class-{n}"][0] for n in range(1, len(PALETTE) + 1)]
    assert classes == list(PALETTE)
    assert all(COLOURS[f"class-{n}"][0] == COLOURS[f"class-{n}"][1] for n in range(1, len(PALETTE) + 1))
    assert f"class-{len(PALETTE) + 1}" not in COLOURS


def test_every_colour_token_is_measured():
    measured = {name for spec in (TEXT_PAIRS, UI_PAIRS) for pair in spec for name in pair}
    unmeasured = sorted(set(COLOURS) - measured - {"border"})  # --border is decoration only (cards, dividers)
    assert not unmeasured, f"colour tokens without a contrast check: {unmeasured}"


def test_both_themes_really_differ():
    assert COLOURS["bg"][0] != COLOURS["bg"][1]
    assert luminance(COLOURS["bg"][0]) > 0.5 > luminance(COLOURS["bg"][1])


def test_the_formula_matches_known_values():
    assert ratio("#000000", "#ffffff") == pytest.approx(21.0)
    assert ratio("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


def test_every_area_selector_uses_its_own_tokens():
    css = TOKENS.read_text(encoding="utf-8")
    for area in (*AREAS[:-1], "settings"):
        token = "neutral" if area == "settings" else area
        rule = re.search(rf'\[data-area="{area}"\]\s*\{{([^}}]*)\}}', css)
        assert rule, area
        assert f"--area: var(--area-{token})" in rule.group(1)
        assert f"--area-soft: var(--area-{token}-soft)" in rule.group(1)
