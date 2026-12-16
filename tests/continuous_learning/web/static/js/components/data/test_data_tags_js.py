from tests.continuous_learning.web.page_helpers import read_static


def test_the_data_page_shows_and_filters_the_tags_in_its_own_module():
    tags = read_static("js", "components", "data", "data-tags.js")
    assert 'insertBefore(button, q("#selection-remove"))' in tags
    assert "createTagFilter(" in tags and "createTagEditor(" in tags and "applyTagChange(" in tags
    assert "markDecorate(cell, image);" in read_static("js", "components", "data", "data-build.js")
    selection = read_static("js", "components", "data", "data-selection.js")
    assert "extra: stackParts(lightboxFlag(s), lightboxTags(s))" in selection
    assert "...tagQuery(s.tags)" in read_static("js", "components", "data", "data-state.js")
    assert "buildTags(s);" in read_static("js", "components", "data-library.js")
    paint = read_static("js", "components", "data", "data-paint.js")
    assert "|| tagged;" in paint and 'ui.tags.nomatch"' in paint
