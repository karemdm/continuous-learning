# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "review-source.js")

SOURCE = """
const review = document.createElement("button");
review.className = "is-review";
const segments = document.createElement("div");
segments.append(review);
const s = { model: "m3", newer: null, counts: { to_review: 4 }, state: { segment: "to_label" }, justShown: null, showState: "idle", source: document.createElement("div"), segments };
const read = () => ({
  hidden: s.source.hidden,
  quiet: s.source.classList.contains("is-quiet"),
  newer: s.source.classList.contains("is-newer"),
  text: s.source.querySelector(".review-source-text")?.textContent ?? null,
  button: s.source.querySelector(".review-show")?.textContent ?? null,
  tooltip: review.title,
});
"""


@needs_node
def test_the_model_line_is_a_tooltip_until_a_newer_version_is_offered_with_show():
    shown = dom_run(
        MODULE,
        SOURCE
        + """
        mod.paintSource(s);
        const quiet = read();
        s.newer = "m4";
        mod.paintSource(s);
        const offered = read();
        s.onShow = async () => undefined;
        await mod.show(s);
        return { quiet, offered, shown: read(), model: s.model, after: s.newer };
        """,
    )
    assert shown["quiet"] == {
        "hidden": False,
        "quiet": True,
        "newer": False,
        "text": "ui.review.source",
        "button": None,
        "tooltip": "ui.review.source",
    }
    assert shown["offered"]["newer"] and shown["offered"]["text"] == "ui.review.newer.text"
    assert shown["offered"]["button"] == "ui.review.newer.showui.review.newer.key"
    assert shown["shown"]["quiet"] and (shown["model"], shown["after"]) == ("m4", None)


@needs_node
def test_a_show_that_fails_offers_retry_and_without_a_model_the_line_is_hidden():
    shown = dom_run(
        MODULE,
        SOURCE
        + """
        s.newer = "m4";
        s.onShow = async () => { throw new Error("down"); };
        await mod.show(s);
        const failed = read();
        Object.assign(s, { model: null, newer: null });
        mod.paintSource(s);
        return { failed, none: read() };
        """,
    )
    assert shown["failed"]["text"] == "ui.review.newer.failed" and shown["failed"]["button"] == "ui.retry"
    assert shown["none"]["hidden"]
