from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.core.errors import texts


@needs_node
def test_with_the_clusters_hidden_the_empty_selection_never_mentions_a_cluster():
    # hidden clusters still read "Pick a cluster or draw on the map"
    code = "[[true, true], [true, false], [false, true], [false, false]].map(([c, f]) => emptyKey(c, f))"
    keys = node_json(("components", "curation", "curation-findings-view.js"), "emptyKey", code)
    assert keys[:2] == ["ui.curation.nothing_selected", "ui.curation.nothing_selected_plain"]
    for lang in ("pt", "en"):
        hidden = [texts(lang)[key] for key in keys[2:]]
        assert all("cluster" not in text.lower() for text in hidden), hidden


@needs_node
def test_the_health_chip_of_an_image_comes_from_the_tiles_the_server_flagged():
    shown = dom_run(
        ("components", "curation", "curation-findings-view.js"),
        """
        const health = { ready: true, findings: {}, flagged: { x: ["odd", "blurry"] } };
        const s = { parts: { findings: null, labelCheck: null, health } };
        const cell = document.createElement("div");
        mod.decorateFinding(s, cell, { id: "x" });
        const other = document.createElement("div");
        mod.decorateFinding(s, other, { id: "y" });
        return { more: cell.querySelector(".cur-finding-more").textContent,
                 title: cell.querySelector(".cur-finding").getAttribute("title"),
                 none: other.children.length };
        """,
    )
    assert shown["more"] == "+1" and shown["none"] == 0
    assert shown["title"].count(",") == 1  # one chip per tile, read without the findings of the scope
