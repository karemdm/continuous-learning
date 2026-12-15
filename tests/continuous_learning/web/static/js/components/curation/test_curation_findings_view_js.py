from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts


@needs_node
def test_with_the_clusters_hidden_the_empty_selection_never_mentions_a_cluster():
    # issue #1421: hidden clusters still read "Pick a cluster or draw on the map"
    code = "[[true, true], [true, false], [false, true], [false, false]].map(([c, f]) => emptyKey(c, f))"
    keys = node_json(("components", "curation", "curation-findings-view.js"), "emptyKey", code)
    assert keys[:2] == ["ui.curation.nothing_selected", "ui.curation.nothing_selected_plain"]
    for lang in ("pt", "en"):
        hidden = [texts(lang)[key] for key in keys[2:]]
        assert all("cluster" not in text.lower() for text in hidden), hidden
    assert "m.onClusters?.();" in read_static("js", "components", "curation", "map-toolbar.js")
