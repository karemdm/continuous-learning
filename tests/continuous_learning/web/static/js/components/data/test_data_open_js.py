from tests.continuous_learning.web.page_helpers import read_static


def test_data_opens_on_the_images_after_an_import():
    # the tab of the last visit (Tasks or Curation) would hide the images an import just added
    opened = read_static("js", "components", "data", "data-open.js")
    finished = read_static("js", "components", "data", "data-import.js")
    assert "landOnImages(s, last)" in opened and "landedKey(s.project.id)" in opened
    assert 'showTab(s, "images")' in finished and "landedKey(s.project.id)" in finished
