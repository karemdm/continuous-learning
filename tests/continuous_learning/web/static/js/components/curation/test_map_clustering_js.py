from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json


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


MODULE = ("components", "curation", "map-clustering.js")


@needs_node
def test_the_clustering_options_give_one_line_of_help_per_method_and_disable_what_needs_sklearn():
    shown = dom_run(
        MODULE,
        """
        const part = mod.clusteringPart(null, () => {});
        const select = part.querySelector("select");
        const help = part.querySelector(".cur-options-help");
        const helpOf = [];
        for (const method of ["auto", "kmeans", "hdbscan", "ward"]) {
          select.value = method;
          select.dispatchEvent(new Event("change"));
          helpOf.push([help.textContent, part.querySelector(".cur-cluster-count").hidden]);
        }
        return {
          options: select.querySelectorAll("option").map((o) => [o.getAttribute("value"), o.disabled]),
          helpOf,
          extra: part.querySelectorAll(".cur-options-help").length,
        };
        """,
    )
    assert shown["options"] == [["auto", False], ["kmeans", False], ["hdbscan", True], ["ward", True]]
    expected = [f"ui.curation.map.cluster_help.{name}" for name in ("auto", "kmeans", "hdbscan", "ward")]
    assert [help for help, _ in shown["helpOf"]] == expected
    assert [hidden for _, hidden in shown["helpOf"]] == [True, False, True, False]
    assert shown["extra"] == 2


@needs_node
def test_a_method_that_needs_the_umap_install_says_so_in_its_option_while_it_is_off():
    shown = dom_run(
        MODULE,
        """
        const part = mod.clusteringPart(null, () => {});
        return {
          texts: part.querySelectorAll("option").map((o) => o.textContent),
          on: mod.methodOption("hdbscan", true),
        };
        """,
    )
    locked = "ui.curation.map.cluster_method_locked"
    names = [f"ui.curation.map.cluster_method.{name}" for name in ("auto", "kmeans")]
    assert shown["texts"] == [*names, locked, locked]
    assert shown["on"] == "ui.curation.map.cluster_method.hdbscan"


@needs_node
def test_applying_hands_over_the_method_and_a_clamped_k_and_a_fallback_is_explained():
    shown = dom_run(
        MODULE,
        """
        const picked = [];
        const info = { method: "auto", k: null, chosen: { method: "kmeans", k: 9 }, sklearn: true };
        const part = mod.clusteringPart(info, (choice) => picked.push(choice));
        const select = part.querySelector("select");
        part.querySelector(".cur-cluster-k").value = "400";
        part.querySelector("button").click();
        select.value = "hdbscan";
        part.querySelector("button").click();
        return {
          picked,
          current: select.value,
          notes: part.querySelectorAll(".cur-options-help").map((p) => p.textContent),
        };
        """,
    )
    assert shown["picked"] == [{"method": "kmeans", "k": 50}, {"method": "hdbscan", "k": None}]
    assert shown["current"] == "hdbscan"
    assert "ui.curation.map.cluster_fallback" in shown["notes"]
    assert "ui.curation.map.cluster_extra" not in shown["notes"]
