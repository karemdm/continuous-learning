"""The folded legend of Data floats inside the window and closes like any popover (issue #1152)."""

from pathlib import Path

COMPONENTS = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "continuous_learning"
    / "web"
    / "static"
    / "js"
    / "components"
)


def test_the_legend_is_a_popover_placed_inside_the_window():
    legend = (COMPONENTS / "provenance-legend.js").read_text(encoding="utf-8")
    assert "createPopover(" in legend and "placeFloating(body, button)" in legend
    float_js = (COMPONENTS / "float.js").read_text(encoding="utf-8")
    assert "window.innerWidth" in float_js and '"fixed"' in float_js
