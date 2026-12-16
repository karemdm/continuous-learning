from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_the_choice_keeps_k_only_for_k_means_and_ward_and_within_range():
    code = """[clusteringChoice("auto", "9"), clusteringChoice("kmeans", "12"),
      clusteringChoice("ward", "999"),
      clusteringChoice("kmeans", ""), clusteringChoice("hdbscan", "4"),
      methodAvailable("ward", false), methodAvailable("kmeans", false), methodAvailable("hdbscan", true)]"""
    found = node_json(
        ("components", "curation", "map-clustering.js"), "clusteringChoice, methodAvailable", code
    )
    assert found == [
        {"method": "auto", "k": None},
        {"method": "kmeans", "k": 12},
        {"method": "ward", "k": 50},
        {"method": "kmeans", "k": 8},
        {"method": "hdbscan", "k": None},
        False,
        True,
        True,
    ]


def test_the_map_options_hold_the_clustering_with_one_line_of_help_per_method():
    code = read_static("js", "components", "curation", "map-clustering.js")
    assert 'export const METHODS = ["auto", "kmeans", "hdbscan", "ward"];' in code
    assert "help.textContent = methodTexts(select.value).help;" in code
    assert "disabled: !methodAvailable(method, info.sklearn)" in code
    toolbar = read_static("js", "components", "curation", "map-toolbar.js")
    assert "data.ready ? clusteringPart(data.clustering, (choice) => {" in toolbar
    curation_map = read_static("js", "components", "curation", "curation-map.js")
    assert "cluster: (choice) => update(m, () => setClustering(m.project.id, choice))" in curation_map
