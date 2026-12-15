from tests.continuous_learning.web.page_helpers import read_static


def test_the_type_switcher_shows_only_from_two_types():
    switcher = read_static("js", "components", "type-switcher.js")
    assert "types.length >= 2" in switcher and "hidden: !needsSwitcher(types)" in switcher
