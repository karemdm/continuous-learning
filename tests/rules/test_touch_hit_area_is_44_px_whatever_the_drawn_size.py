"""On touch every button, link button and plain link of the page has a 44 px hit area (#1209, docs/UX.md 5.1).

The hit area is an invisible ::after centred on the control and at least --hit-min tall and wide, so it no
longer depends on the control being drawn at --control-sm/md/lg (a 16 px link button got 24 px, a 36 px button
40 px). Plain links (`.hit`) get the same area; the stacked links of the Labels card and the polygon modes
keep 44 px rows.
"""

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web" / "static"
CSS = WEB / "css"


def touch_block(css: str) -> str:
    start = css.index("@media (pointer: coarse), (max-width: 767px) {\n  .hit")
    return css[start : css.index("\n}\n", start)]


def test_the_hit_area_is_centred_and_at_least_hit_min():
    block = touch_block((CSS / "app.css").read_text(encoding="utf-8"))
    assert ".btn::after, .hit::after" in block
    assert "block-size: max(100%, var(--hit-min));" in block
    assert "inline-size: max(100%, var(--hit-min));" in block
    assert "translate: -50% -50%;" in block


def test_no_hit_area_is_computed_from_the_control_height():
    css = (CSS / "app.css").read_text(encoding="utf-8")
    assert not re.search(r"\.btn(-sm|-lg)?::after \{ inset-block: calc\(", css)


def test_plain_links_get_the_hit_area():
    reserve = (WEB / "js" / "components" / "reserve-link.js").read_text(encoding="utf-8")
    assert "reserve-link hit" in reserve
    card = (WEB / "js" / "components" / "project-card.js").read_text(encoding="utf-8")
    assert 'el("a", { class: "hit", href: projectHref(project.id), text: project.name })' in card


def test_stacked_links_and_polygon_modes_keep_44_px_rows():
    projects = (CSS / "projects.css").read_text(encoding="utf-8")
    assert ".labels-link .btn-link { min-block-size: var(--hit-min); }" in projects
    shapes = (CSS / "label-shapes.css").read_text(encoding="utf-8")
    modes = ".poly-options .poly-modes > .segmented-btn, .poly-option"
    assert f"{modes} {{ min-block-size: var(--hit-min); }}" in shapes
