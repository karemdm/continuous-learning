"""The colours of the interface meet WCAG 2.x AA contrast in BOTH themes.

``tokens.css`` is parsed (``--name: light-dark(#light, #dark)`` or a plain ``#rrggbb``) and every pair that is
drawn together is measured:

- text on its backgrounds: at least 4.5:1;
- large text, icons, focus rings, control borders, the class ring and the overlay colours: at least 3:1;
- the 24 class colours (``classes.PALETTE``, docs/UX.md 5.4) are one value for both themes, so no colour can
  have 3:1 on a white and on a black surface; they are drawn in a ring (``--class-ring``) by the class name.
  Their tests are below: black or white text by luminance, the halo of an overlay on image-like greys, and
  separation under colour-vision deficiency (Machado 2009 matrices, CIE76 colour difference).

A new colour token is added to ``TEXT_PAIRS`` or ``UI_PAIRS`` here, or the last test fails.
"""

import itertools
import math
import re
from pathlib import Path

import pytest

from continuous_learning.projects.classes import PALETTE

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
CSS_DIR = TOKENS.parent
CHIP_JS = TOKENS.parents[1] / "js" / "components" / "class-chip.js"
RGBA = re.compile(r"--([\w-]+):\s*rgb\((\d+) (\d+) (\d+) / ([\d.]+)\)")
PLAIN = re.compile(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})\s*;")
AREAS = ("overview", "data", "label", "models", "evaluate", "neutral")
SEMANTIC = ("ok", "warn", "danger", "info")
SURFACES = ("bg", "surface", "surface-2")
TEXT_SURFACES = (
    *SURFACES,
    "surface-3",
)  # text also sits on the active nav item, the pressed segment, a selected row
# the stylesheets of the interface: every one in the folder, so a new sheet is checked too,
# except the tokens and the ones that paint in the class colour on purpose
NOT_CHECKED = {
    "tokens.css": "it defines the colours, it does not use them",
    "overlays.css": "it paints the shapes of the images in the class colour on purpose",
}
SHEETS = tuple(sorted(sheet.name for sheet in CSS_DIR.glob("*.css") if sheet.name not in NOT_CHECKED))
LABEL_SHEETS = (
    "label.css",
    "label-panel.css",
    "label-responsive.css",
    "label-learn.css",
    "label-side.css",
    "label-shapes.css",
)


def test_every_stylesheet_but_the_listed_ones_is_checked():
    assert {"checks.css", "curation.css", "draw.css", "flags.css", "tags.css", "templates.css"} <= set(SHEETS)
    assert not set(NOT_CHECKED) & set(SHEETS)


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
    [(fg, bg) for fg in ("text", "text-2", "muted") for bg in TEXT_SURFACES]
    + [
        (fg, "brand-soft") for fg in ("text", "text-2", "muted", "brand")
    ]  # selected row, filter chip, info banner
    + [("reference", bg) for bg in (*SURFACES, "brand-soft")]  # reference badge text
    + [("on-class-dark", "on-class-light")]  # placeholder pair so both text colours are measured, see below
    + [
        (f"area-{area}", bg) for area in AREAS for bg in SURFACES
    ]  # nav icons and markers (3:1 needed, 4.5 kept)
    + [("brand", bg) for bg in TEXT_SURFACES]  # links, the pressed chip, the selected tab
    + [
        ("on-brand", "brand"),
        ("on-brand", "brand-hover"),
        ("on-brand", "danger"),
    ]  # primary and danger buttons
    + [(name, bg) for name in SEMANTIC for bg in (*SURFACES, f"{name}-soft")]  # badges, banners and text
    + [("text", f"{name}-soft") for name in SEMANTIC]
)
# drawn as UI parts, large text or non-text: 3:1
UI_PAIRS: list[tuple[str, str]] = (
    [("focus", bg) for bg in (*TEXT_SURFACES, "brand-soft")]
    + [("control-border", bg) for bg in (*SURFACES, "brand-soft")]
    + [("text", bg) for bg in SURFACES]  # --class-ring is --text: the ring that shows a class swatch
    + [("brand", bg) for bg in (*SURFACES, "brand-soft")]  # progress fill, selection, the underline of a tab
    + [("reference", bg) for bg in SURFACES]
    + [
        ("focus-inner", "focus-outer"),
        ("focus-inner", "canvas"),
    ]  # the white halo and focus ring on the image stage
    + [(name, f"{name}-soft") for name in (*SEMANTIC, "brand")]  # an icon or a bar beside its soft fill
    # lines on the image stage, in both values of --canvas (a design review found the theme tokens at 2.4
    # to 2.7:1 on the light value; warn: the outline of the geometry checks), and the black and white
    # sandwich of handles and chips
    + [(f"{name}-on-canvas", "canvas") for name in ("selected", "suggest", "reference", "warn")]
    + [("handle-ring", "handle-fill")]
    # the level icons of a suggestion chip also sit on the pressed segment and the selected row
    + [(name, "surface-3") for name in ("ok", "warn", "muted")]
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
def test_a_semantic_border_at_40_percent_still_has_a_visible_edge_on_its_soft_fill(theme):
    # a strip has a 1 px border of the semantic colour at 40% over its soft fill (decoration; the icon and the
    # title say it), so it is only checked to be a real step away from the fill
    for name in (*SEMANTIC, "brand"):
        fill = COLOURS[f"{name}-soft"][theme]
        edge = mix(COLOURS[name][theme], fill, 0.4)
        assert ratio(edge, fill) > 1.1, name


def test_no_row_chip_or_tile_is_filled_or_framed_in_a_class_colour():
    # a class colour is a swatch next to the name: no tint, no coloured fill or border (only the overlays on
    # the image stage and the stacked progress bar of the Label header fill with it)
    allowed = {
        ".class-swatch",
        ".swatch",
        ".color-preview",
        ".picker-handle",
        ".progress-seg",
        ".canvas.has-suggestion",
        ".person-chip",  # a person's label is filled with the class colour: solid = a person
        ".person-mark",
    }
    for sheet in SHEETS:
        css = re.sub(r"/\*.*?\*/", "", (CSS_DIR / sheet).read_text(encoding="utf-8"), flags=re.S)
        assert "color-mix(in srgb, var(--c" not in css.replace("var(--c, var(--brand))", ""), sheet
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
            if "var(--c)" in body and not any(name in selector for name in allowed):
                assert "background: var(--c)" not in body and "border" not in body, (sheet, selector.strip())


def test_the_dashed_line_of_a_suggestion_is_the_control_border():
    # --suggest-line is an alias, so its 3:1 is the one of --control-border measured above
    css = TOKENS.read_text(encoding="utf-8")
    assert re.search(r"--suggest-line:\s*var\(--control-border\)", css)
    label = "".join((CSS_DIR / sheet).read_text(encoding="utf-8") for sheet in LABEL_SHEETS)
    assert "dashed var(--suggest-line)" in label and "dashed var(--brand)" not in label


def test_the_class_tokens_are_the_palette_of_the_classes():
    classes = [COLOURS[f"class-{n}"][0] for n in range(1, len(PALETTE) + 1)]
    assert classes == list(PALETTE)
    assert all(COLOURS[f"class-{n}"][0] == COLOURS[f"class-{n}"][1] for n in range(1, len(PALETTE) + 1))
    assert f"class-{len(PALETTE) + 1}" not in COLOURS


def test_both_themes_really_differ():
    assert COLOURS["bg"][0] != COLOURS["bg"][1]
    assert luminance(COLOURS["bg"][0]) > 0.5 > luminance(COLOURS["bg"][1])


def test_the_formula_matches_known_values():
    assert ratio("#000000", "#ffffff") == pytest.approx(21.0)
    assert ratio("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


def test_every_area_selector_uses_its_own_accent_token():
    # the older names (learn, review, evolve, projects) still select an accent while the screens move
    token_of = {
        "projects": "overview",
        "overview": "overview",
        "data": "data",
        "label": "label",
        "learn": "models",
        "models": "models",
        "review": "evaluate",
        "evaluate": "evaluate",
        "evolve": "evaluate",
        "settings": "neutral",
    }
    css = TOKENS.read_text(encoding="utf-8")
    for area, token in token_of.items():
        rule = re.search(rf'\[data-area="{area}"\][^{{]*\{{([^}}]*)\}}', css)
        assert rule, area
        assert f"--area: var(--area-{token})" in rule.group(1), area
    assert not re.search(r"--area-[\w-]*soft\s*:\s*light-dark", css), "area soft fills are gone"


def test_an_area_colour_is_only_an_accent_on_the_navigation():
    # 2 px marker and icon of the nav item: never a fill, a button, a title or a border of a card
    for sheet in SHEETS:
        css = re.sub(r"/\*.*?\*/", "", (CSS_DIR / sheet).read_text(encoding="utf-8"), flags=re.S)
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
            if "var(--area)" in body:
                assert "nav-item" in selector, (sheet, selector.strip())


# ---------------------------------------------------------------- class palette (docs/UX.md 5.4) and overlays

CLASSES = [f"class-{n}" for n in range(1, len(PALETTE) + 1)]
HEAT = [f"heat-{n}" for n in range(1, 8)]
SERIES = [f"series-{n}" for n in range(1, 9)]
IMAGE_GREYS = {"mid-grey": "#808080", "near-black": "#202020", "near-white": "#e0e0e0"}
# CIE76 (Euclidean distance in CIELAB, D65): below this a pair needs another code than colour
MIN_DELTA_E = 10.0
MIN_DELTA_E_NORMAL = 25.0
# Machado, Oliveira and Fernandes 2009, severity 1.0, applied to linear sRGB
CVD = {
    "protanopia": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
    "deuteranopia": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
    "tritanopia": (
        (1.255528, -0.076749, -0.178779),
        (-0.078411, 0.930809, 0.147602),
        (0.004733, 0.691367, 0.303900),
    ),
}


def linear(colour: str) -> list[float]:
    """The linear-light sRGB channels (0 to 1) of ``#rrggbb``."""
    return [
        (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
        for c in (int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    ]


def lab(rgb: list[float]) -> tuple[float, float, float]:
    """CIELAB (D65) of linear sRGB channels."""
    x = 0.4124564 * rgb[0] + 0.3575761 * rgb[1] + 0.1804375 * rgb[2]
    y = 0.2126729 * rgb[0] + 0.7151522 * rgb[1] + 0.0721750 * rgb[2]
    z = 0.0193339 * rgb[0] + 0.1191920 * rgb[1] + 0.9503041 * rgb[2]

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116

    fx, fy, fz = f(x / 0.95047), f(y), f(z / 1.08883)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def seen_by(colour: str, kind: str | None) -> tuple[float, float, float]:
    """The Lab colour a person sees: ``kind`` is a key of ``CVD`` or None for normal vision."""
    rgb = linear(colour)
    if kind is not None:
        rgb = [min(1.0, max(0.0, sum(m * c for m, c in zip(row, rgb, strict=True)))) for row in CVD[kind]]
    return lab(rgb)


def on_class(colour: str) -> str:
    """Black or white text by luminance, as ``onColor`` in class-chip.js."""
    return "#000000" if ratio(colour, "#000000") > ratio(colour, "#ffffff") else "#ffffff"


def test_text_on_every_class_colour_is_black_or_white_by_luminance_with_4_5_to_1():
    assert COLOURS["on-class-dark"][0] == "#000000" and COLOURS["on-class-light"][0] == "#ffffff"
    low = [(c, round(ratio(c, on_class(c)), 2)) for c in PALETTE if ratio(c, on_class(c)) < 4.5]
    assert not low, f"below 4.5:1: {low}"
    # the same rule in the interface
    assert "(luminance + 0.05) * (luminance + 0.05) > 0.0525" in CHIP_JS.read_text(encoding="utf-8")


@pytest.mark.parametrize("theme", [0, 1], ids=["light", "dark"])
def test_a_class_swatch_is_seen_on_both_themes_through_its_ring(theme):
    # a colour cannot have 3:1 on a white and on a black surface at once; the ring (--text) has it on both
    assert re.search(r"--class-ring:\s*var\(--text\)", TOKENS.read_text(encoding="utf-8"))
    assert "var(--class-ring)" in (CSS_DIR / "projects.css").read_text(encoding="utf-8")
    ring = COLOURS["text"][theme]
    low = [
        (bg, round(ratio(ring, COLOURS[bg][theme]), 2))
        for bg in SURFACES
        if ratio(ring, COLOURS[bg][theme]) < 3
    ]
    assert not low, f"ring below 3:1: {low}"


def halo(token: str, ground: str) -> str:
    """The colour of a halo token (``rgb(r g b / alpha)``) over ``ground``."""
    tokens = {name: (r, g, b, a) for name, r, g, b, a in RGBA.findall(TOKENS.read_text(encoding="utf-8"))}
    r, g, b, alpha = tokens[token]
    return mix("#" + "".join(f"{int(c):02x}" for c in (r, g, b)), ground, float(alpha))


@pytest.mark.parametrize("ground", IMAGE_GREYS.values(), ids=IMAGE_GREYS.keys())
def test_the_halo_of_an_overlay_has_3_to_1_on_image_like_greys(ground):
    # the outline sits between a white halo outside and a black line inside; one of them reads on any grey
    outer, inner = halo("halo-outer", ground), halo("halo-inner", ground)
    assert max(ratio(outer, ground), ratio(inner, ground)) >= 3, (outer, inner)
    # and each class colour has 3:1 against the black or the white next to it
    low = [c for c in PALETTE if max(ratio(c, "#000000"), ratio(c, "#ffffff")) < 3]
    assert not low


def test_overlay_widths_and_fills_follow_the_spec():
    css = TOKENS.read_text(encoding="utf-8")
    for token, value in {
        "overlay-outline-width": "3px",
        "overlay-halo-width": "1.5px",
        "overlay-inner-width": "1px",
        "fill-box": "0",
        "fill-polygon": "0.18",
        "fill-mask": "0.35",
    }.items():
        assert re.search(rf"--{token}:\s*{re.escape(value)}\s*;", css), token
    for token in ("suggest", "reference", "selected", "human", "heat-opacity", "heat-ramp", "suggest-dash"):
        assert f"--{token}:" in css, token


def test_the_palette_is_apart_for_normal_vision_and_for_each_colour_vision_deficiency():
    # The colour is never alone (the name is always next to a swatch), so a close pair is not fatal, but it is
    # only accepted when the two colours are far apart in palette order (6 or more places: classes that
    # are assigned in order and rarely look alike on screen at once).
    too_close = []
    for kind in (None, *CVD):
        labs = [seen_by(c, kind) for c in PALETTE]
        for i, j in itertools.combinations(range(len(PALETTE)), 2):
            distance = math.dist(labs[i], labs[j])
            if distance < (MIN_DELTA_E if kind else MIN_DELTA_E_NORMAL) and j - i < 6:
                too_close.append((kind, i + 1, j + 1, round(distance, 1)))
    assert not too_close, f"close in colour and near in palette order: {too_close}"


def test_the_palette_has_no_pair_below_five_delta_e_under_any_simulation():
    # a hard floor: even far apart in order, two colours this close would be a poor palette
    worst = min(
        math.dist(seen_by(a, kind), seen_by(b, kind))
        for kind in (None, *CVD)
        for a, b in itertools.combinations(PALETTE, 2)
    )
    assert worst >= 5, worst


def test_the_heatmap_ramp_rises_in_lightness_and_stays_apart_for_everyone():
    ramp = [COLOURS[name][0] for name in HEAT]
    assert all(COLOURS[name][0] == COLOURS[name][1] for name in HEAT)
    for kind in (None, *CVD):
        lightness = [seen_by(c, kind)[0] for c in ramp]
        assert lightness == sorted(lightness) and len(set(lightness)) == len(lightness), kind
        steps = [math.dist(seen_by(a, kind), seen_by(b, kind)) for a, b in zip(ramp, ramp[1:], strict=False)]
        assert min(steps) >= 12, (kind, steps)


def test_the_chart_series_stand_out_from_the_surface_and_from_the_next_series_for_everyone():
    # a series has a marker shape, a legend and a table view beside its colour, so 2:1 is the floor in light;
    # the dark steps reach 3:1
    for theme, floor in ((0, 2), (1, 3)):
        surface = COLOURS["surface"][theme]
        low = [name for name in SERIES if ratio(COLOURS[name][theme], surface) < floor]
        assert not low, (theme, low)
        for kind in (None, *CVD):
            seen = [seen_by(COLOURS[name][theme], kind) for name in SERIES]
            steps = [math.dist(a, b) for a, b in zip(seen, seen[1:], strict=False)]
            assert min(steps) >= 12, (theme, kind, steps)


def grey(level: int) -> str:
    """A grey ``#rrggbb`` of one level (0 to 255)."""
    return "#" + f"{level:02x}" * 3


def test_the_two_tone_focus_ring_shows_on_any_background():
    inner, outer = COLOURS["focus-inner"][0], COLOURS["focus-outer"][0]
    assert COLOURS["focus-inner"][0] == COLOURS["focus-inner"][1]
    assert COLOURS["focus-outer"][0] == COLOURS["focus-outer"][1]
    backgrounds = [grey(level) for level in range(0, 256, 5)] + list(PALETTE)
    backgrounds += [COLOURS[f"area-{a}"][t] for a in AREAS for t in (0, 1)]
    backgrounds += [COLOURS[name][t] for name in ("brand", "brand-hover", "danger") for t in (0, 1)]
    best = {bg: max(ratio(inner, bg), ratio(outer, bg)) for bg in backgrounds}
    low = {bg: round(value, 2) for bg, value in best.items() if value < 3}
    assert not low, f"focus ring below 3:1: {low}"
    tokens = TOKENS.read_text(encoding="utf-8")
    assert "--focus-ring:  2px solid var(--focus-outer);" in tokens
    assert "--focus-halo:  0 0 0 2px var(--focus-inner);" in tokens
    # every keyboard ring is the two-tone one: a one-colour ring vanished on a selected card of the same blue
    every_css = "".join(p.read_text(encoding="utf-8") for p in CSS_DIR.glob("*.css"))
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", every_css):
        if ":focus-visible" in selector:
            assert not re.search(r"outline:\s*\d+px solid var\(--(focus|brand)\)", body), selector.strip()


def test_the_top_bar_is_neutral_and_the_window_has_no_area_bar():
    css = (CSS_DIR / "shell.css").read_text(encoding="utf-8")
    assert "body::before" not in css and "body::before" not in (CSS_DIR / "app.css").read_text(
        encoding="utf-8"
    )
    assert re.search(r"\.topbar\s*\{[^}]*background: var\(--surface\);", css, re.S)
    assert re.search(r"\.topbar\s*\{[^}]*block-size: 48px;", css, re.S)  # 48 px, the same in every section
    assert not re.search(r"--area-bar|--area-soft:\s*light-dark", TOKENS.read_text(encoding="utf-8"))
    nav = re.search(r'\.nav-item\[aria-current="page"\]\s*\{([^}]*)\}', css)
    assert (
        nav
        and "background: var(--surface-3)" in nav.group(1)
        and "border-inline-start-color: var(--area)" in nav.group(1)
    )


def test_the_sidebar_and_the_bottom_bar_mark_the_active_section_with_a_two_pixel_accent():
    css = re.sub(r"/\*.*?\*/", "", (CSS_DIR / "shell.css").read_text(encoding="utf-8"), flags=re.S)
    assert re.search(r"\.nav-item\s*\{[^}]*border-inline-start: 2px solid transparent;", css, re.S)
    assert re.search(r"\.nav-item \.icon\s*\{[^}]*color: var\(--area\);", css)  # the icon is tinted
    # on a phone the marker moves to the top edge of the bottom bar item
    assert re.search(
        r'\.bottombar \.nav-item\[aria-current="page"\]\s*\{[^}]*border-block-start-color: var\(--area\)', css
    )
    # the accent never fills: no background, no text colour, nothing but the icon and the marker uses it
    users = [
        selector.strip()
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
        if "var(--area)" in body
    ]
    assert users and all("nav-item" in selector for selector in users), users


def test_one_brand_colour_paints_every_primary_action():
    css = (CSS_DIR / "app.css").read_text(encoding="utf-8")
    assert re.search(
        r"\.btn-primary\s*\{[^}]*background: var\(--brand\);[^}]*color: var\(--on-brand\)", css, re.S
    )
    assert "--brand-hover" in css


def test_every_colour_token_is_measured():
    measured = {name for spec in (TEXT_PAIRS, UI_PAIRS) for pair in spec for name in pair}
    # by the tests above
    measured |= set(CLASSES) | set(HEAT) | set(SERIES) | {"on-class-dark", "on-class-light"}
    # --border and --border-strong are decoration only (cards, dividers, table frames, kbd)
    unmeasured = sorted(set(COLOURS) - measured - {"border", "border-strong"})
    assert not unmeasured, f"colour tokens without a contrast check: {unmeasured}"


def test_every_class_swatch_is_drawn_by_the_shared_component_next_to_a_name():
    # a swatch built by hand skips the ring; only classSwatch (and the "automatic colour" button) builds one
    components = TOKENS.parents[1] / "js" / "components"
    raw = [
        path.name
        for path in components.glob("*.js")
        if path.name != "class-chip.js"
        and re.search(
            r'class: "class-swatch"|"class-swatch class-swatch-auto"',
            path.read_text(encoding="utf-8").replace("pendingColor === null ? ", ""),
        )
    ]
    assert raw == ["class-panel.js"], raw  # the colour button of the add-class form has no class yet
    css = (CSS_DIR / "projects.css").read_text(encoding="utf-8")
    assert re.search(
        r"\.class-swatch\s*\{[^}]*inline-size: 10px;[^}]*box-shadow: 0 0 0 1px var\(--class-ring\)", css, re.S
    )


def test_every_two_tone_hatch_pairs_its_line_with_black_at_3_to_1():
    # a hatch of segmentation (extra, missed, hole) is a coloured line beside a black one:
    # it reads on any image
    css = TOKENS.read_text(encoding="utf-8")
    for name, line in {
        "extra": "suggest-on-canvas",
        "missed": "reference-on-canvas",
        "hole": "handle-fill",
    }.items():
        found = re.search(rf"--hatch-{name}:\s*repeating-linear-gradient\(([^;]*)\);", css)
        assert found and f"var(--{line})" in found.group(1) and "var(--handle-ring)" in found.group(1), name
        assert ratio(COLOURS[line][0], COLOURS["handle-ring"][0]) >= 3, name
    # the polygon editor draws the hole with the same pair and the selected polygon as one frame
    overlays = (CSS_DIR / "overlays.css").read_text(encoding="utf-8")
    assert ".poly-hatch-white { fill: var(--handle-fill); }" in overlays
    assert "poly-ring" not in overlays  # a selected polygon is one frame, like a selected box
    selected = COLOURS["selected-on-canvas"][0]
    assert ratio(selected, COLOURS["handle-ring"][0]) >= 3
    # the class line of a polygon has 3:1 against the black or the white of its sandwich
    assert not [c for c in PALETTE if max(ratio(c, "#000000"), ratio(c, "#ffffff")) < 3]
