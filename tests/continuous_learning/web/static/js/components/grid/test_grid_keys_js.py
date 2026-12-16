from tests.continuous_learning.web.page_helpers import read_static


def test_the_keys_reach_positions_not_drawn_and_a_range_skips_the_pages_not_read():
    keys = read_static("js", "components", "grid", "grid-keys.js")
    assert 'key === "End" ? s.total - 1' in keys  # the end of the whole list, not of what was read
    assert "await ensureImage(s, at);" in keys and "scrollToIndex(s, s.activeIndex);" in keys
    assert "if (s.images[i]) {\n      s.selected.add(s.images[i].id);" in keys.replace("\r\n", "\n")
    assert "export function selectEverything(s, ids = loadedImages(s).map((image) => image.id)) {" in keys
