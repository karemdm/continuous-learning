# ruff: noqa: E501 (lines of JavaScript)
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static


@needs_node
def test_a_loading_shape_shows_after_150_ms_and_offers_a_retry_after_8_s():
    shown = dom_run(
        ("shell", "loading.js"),
        """
        const clock = fakeClock();
        const host = document.createElement("div");
        const retried = [];
        const stop = mod.startLoading(host, "tiles", () => retried.push(1));
        const busy = host.getAttribute("aria-busy");
        await clock.advance(149);
        const early = host.querySelectorAll(".skeleton-tile").length;
        await clock.advance(1);
        const shown = host.querySelectorAll(".skeleton-tile").length;
        await clock.advance(7849);
        const before = host.querySelectorAll(".skeleton-slow").length;
        await clock.advance(1);
        const slow = host.querySelector(".skeleton-slow");
        const words = slow.querySelector("span").textContent;
        slow.querySelector("button").click();
        stop();
        const hidden = document.createElement("div");
        hidden.hidden = true;
        mod.startLoading(hidden, "rows", () => {});
        await clock.advance(200);
        const now = document.createElement("div");
        mod.startLoading(now, "cards", () => {}, 0);
        const shapes = {};
        for (const shape of mod.SHAPES) {
          const place = document.createElement("div");
          mod.startLoading(place, shape, () => {}, 0);
          shapes[shape] = place.querySelectorAll(".skeleton").length > 0;
        }
        return { busy, early, shown, before, words, retried, after: [host.getAttribute("aria-busy"), host.children.length],
          hidden: hidden.children.length, now: now.querySelectorAll(".skeleton-block").length, shapes };
        """,
    )
    assert shown["busy"] == "true" and shown["early"] == 0 and shown["shown"] == 12
    assert shown["before"] == 0 and shown["words"] == "ui.loading.slow" and shown["retried"] == [1]
    assert shown["after"] == [None, 0]  # stopped: the shape and the busy mark are gone
    assert shown["hidden"] == 0  # a hidden host is never drawn on
    assert shown["now"] == 2  # a page that was just drawn empty shows its shape at once
    assert all(shown["shapes"].values()) and len(shown["shapes"]) == 6


@needs_node
def test_data_is_drawn_as_a_map_on_the_map_tab_and_as_tiles_elsewhere():
    shown = dom_run(
        ("shell", "loading.js"),
        """
        const place = document.createElement("div");
        mod.startLoading(place, mod.dataShape("map"), () => {}, 0);
        return {
          shapes: [mod.dataShape("map"), mod.dataShape("curation"), mod.dataShape(undefined)],
          map: place.querySelectorAll(".skeleton-map").length,
        };
        """,
    )
    assert shown["shapes"] == ["map", "tiles", "tiles"] and shown["map"] == 1


def test_every_page_draws_its_loading_shape_and_the_templates_have_its_host(client):
    for page, shape in (("label", "stage"), ("evaluate", "cards"), ("models", "rows")):
        assert f'"{shape}"' in read_static("js", "pages", f"{page}.js")
    assert "dataShape(" in read_static("js", "pages", "data.js")
    for page in ("data", "label", "evaluate", "models", "project"):
        assert re.search(r"startLoading\(.*, 0\);", read_static("js", "pages", f"{page}.js")), page
    page = client.get("/").text
    for name in ("data", "label", "evaluate"):
        assert f'<div class="loading-host" id="{name}-loading"></div>' in page
    assert "models-loading" not in page
