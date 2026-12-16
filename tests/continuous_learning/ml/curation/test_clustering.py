from continuous_learning.ml.curation.clustering import (
    DEFAULT_K,
    Choice,
    choice_path,
    make_choice,
    min_cluster_size,
    parse_label,
    read_choice,
    write_choice,
)


def test_a_choice_keeps_k_only_where_it_counts_and_within_its_range():
    assert make_choice("auto", 5) == Choice("auto")
    assert make_choice("hdbscan", 5) == Choice("hdbscan")
    assert make_choice("kmeans", None) == Choice("kmeans", DEFAULT_K)
    assert make_choice("ward", 999) == Choice("ward", 50) and make_choice("kmeans", 1) == Choice("kmeans", 2)
    assert make_choice("spectral", 4) == Choice()


def test_the_label_kept_with_a_map_reads_back():
    for choice in (Choice(), Choice("kmeans", 12), Choice("hdbscan"), Choice("ward", 3)):
        assert parse_label(choice.label()) == choice
    assert parse_label("nonsense:x") == Choice()


def test_the_choice_of_a_project_is_kept_and_a_damaged_file_reads_as_auto(tmp_path):
    assert read_choice(tmp_path) == Choice()
    write_choice(tmp_path, Choice("ward", 9))
    assert read_choice(tmp_path) == Choice("ward", 9)
    choice_path(tmp_path).write_text("{", encoding="utf-8")
    assert read_choice(tmp_path) == Choice()


def test_hdbscan_keeps_clusters_of_two_percent_of_the_images_at_least_five():
    assert min_cluster_size(100) == 5 and min_cluster_size(1000) == 20
