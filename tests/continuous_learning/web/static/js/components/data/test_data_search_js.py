from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts


def test_the_images_toolbar_has_one_search_field_whose_menu_chooses_the_file_name_or_a_backbone():
    search = read_static("js", "components", "data", "data-search.js")
    # the menu: the file name first, then one entry per backbone; only the box of the choice is shown
    assert 'el("option", { value: NAME, text: t("ui.data.search_mode.name") })' in search
    assert 't("ui.data.search_mode.content", { name: backboneName(option, lang) })' in search
    assert "ds.imageSearch.element.hidden = mode !== NAME;" in search
    assert "ds.textSearch.element.hidden = mode === NAME;" in search
    # changing the kind clears the search of the other one; a backbone goes to the search by content
    assert "ds.textSearch.clear();" in search and "ds.imageSearch.clear();" in search
    assert "ds.textSearch.pick(value);" in search
    # the search by content hides its own select when the screen offers the backbones in its menu
    text = read_static("js", "components", "text-search.js")
    assert "ts.select.hidden = ts.onOptions !== null || ts.options.length < 2;" in text
    assert "ts.onOptions?.(ts.options, ts.chosen);" in text
    build = read_static("js", "components", "data", "data-build.js")
    assert "onOptions: (options, chosen) => s.search?.onOptions(options, chosen)," in build
    assert "s.search.showName();" in read_static("js", "components", "data", "data-views.js")
    css = read_static("css", "data.css")
    assert ".data-search > [hidden] { display: none; }" in css
    for lang in ("pt", "en"):
        words = texts(lang)
        assert "{name}" in words["ui.data.search_mode.content"] and words["ui.data.search_mode.label"]
