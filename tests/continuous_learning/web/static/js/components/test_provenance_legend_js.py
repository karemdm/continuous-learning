from tests.continuous_learning.web.page_helpers import read_label_css, read_static


def test_the_legend_draws_the_suggestion_as_a_neutral_chip_and_the_data_button_is_a_help_control():
    legend = read_static("js", "components", "provenance-legend.js")
    assert "legend-swatch" in legend and "legend-bar" in legend
    assert (
        "is-likely" not in legend and 'icon("check")' not in legend
    )  # no level icon: a lone check reads as accepted
    assert (
        'icon("help")' in legend and 'icon("question")' not in legend
    )  # the diamond is the level Don't know
    assert "help:" in read_static("js", "shell", "icons.js")
    assert "@media (min-width: 768px)" in read_label_css()
