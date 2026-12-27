# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "interval-bar.js")


@needs_node
def test_the_bar_places_the_interval_and_clips_it_to_0_and_1():
    bar, clipped = node_json(
        MODULE,
        "barPlaces",
        "[barPlaces({value: 0.41, low: 0.3, high: 0.52}), barPlaces({value: 1.2, low: -0.1, high: 1}, 100)]",
    )
    assert bar == {"low": 28.8, "high": 49.9, "point": 39.4}
    assert clipped == {"low": 0, "high": 100, "point": 100}


@needs_node
def test_the_bar_is_a_hidden_track_band_and_point():
    shown = dom_run(
        MODULE,
        """
        const bar = mod.intervalBar({ value: 0.5, low: 0.25, high: 0.75 });
        return [bar.getAttribute("aria-hidden"), bar.children.map((part) => part.getAttribute("class"))];
        """,
    )
    assert shown == ["true", ["interval-track", "interval-band", "interval-point"]]
