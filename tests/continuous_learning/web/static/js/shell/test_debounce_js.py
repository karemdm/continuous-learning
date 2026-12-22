# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "debounce.js")


@needs_node
def test_only_the_last_call_runs_after_the_delay_with_its_arguments_and_cancel_drops_it():
    shown = dom_run(
        MODULE,
        """
        window.setTimeout = setTimeout;
        window.clearTimeout = clearTimeout;
        const seen = [];
        const later = new mod.Debounce((value) => seen.push(value), 20);
        later.run("a");
        later.run("b");
        const before = [...seen];
        await new Promise((done) => setTimeout(done, 60));
        const once = [...seen];
        later.run("c");
        later.cancel();
        await new Promise((done) => setTimeout(done, 60));
        return { before, once, after: [...seen] };
        """,
    )
    assert shown == {"before": [], "once": ["b"], "after": ["b"]}
