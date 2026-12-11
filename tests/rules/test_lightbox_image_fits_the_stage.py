"""The Data lightbox image sits in a definite area of the stage, so it is scaled down to fit (issue #1170)."""

import re
from pathlib import Path

CSS = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "continuous_learning"
    / "web"
    / "static"
    / "css"
    / "data.css"
)


def _rule(selector: str) -> str:
    match = re.search(r"^" + re.escape(selector) + r" \{(.*?)\}", CSS.read_text(encoding="utf-8"), re.M)
    assert match, selector
    return match.group(1)


def test_the_figure_has_a_definite_area_and_clips_and_the_image_has_max_sizes():
    figure = _rule(".lightbox-figure")
    assert "grid-template: minmax(0, 1fr) / minmax(0, 1fr)" in figure and "overflow: hidden" in figure
    image = _rule(".lightbox-img")
    assert "max-inline-size: 100%" in image and "max-block-size: 100%" in image
