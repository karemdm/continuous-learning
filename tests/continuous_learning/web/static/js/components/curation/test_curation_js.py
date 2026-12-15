from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts


def test_the_gallery_opens_from_four_places_and_a_tile_click_opens_the_lightbox():
    # issue #1421 (gallery): View images, a double click on a cluster, Enter on a chip or region, Show images;
    # the selection grid under the map ignored a click (its onOpen was empty)
    curation = read_static("js", "components", "curation", "curation.js")
    assert "onOpen: (index) => viewImage(s, s.grid, index), clickOpens: true" in curation
    assert "view: () => openGroup(s, currentGroup(s))" in curation
    assert "onOpenGroup: (group) => openGroup(s, group)" in curation
    tools = read_static("js", "components", "curation", "map-tools.js")
    assert 'm.onOpenGroup?.({ kind: "cluster", id: m.focusCluster });' in tools
    map_js = read_static("js", "components", "curation", "curation-map.js")
    assert 'if (event.key === "Enter" && chip) {' in map_js
    regions = read_static("js", "components", "curation", "curation-regions.js")
    assert regions.count('hooks.open({ kind: "region", id: region.id })') == 2
    grid = read_static("js", "components", "image-grid.js")
    assert "} else if (s.clickOpens) {\n    setActive(s, index);\n    s.onOpen(index);" in grid.replace(
        "\r\n", "\n"
    )
    gallery = read_static("js", "components", "curation", "curation-gallery.js")
    assert 'event.key === "[" ? -1 : 1' in gallery and "clickOpens: true" in gallery
    assert "g.dialog.showModal();" in gallery and "createActionBar(s," in gallery
    css = read_static("css", "curation.css")
    assert ".cur-gallery .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }" in css
    assert texts("pt")["ui.curation.gallery.back"] == "Voltar ao mapa"
    assert texts("en")["ui.curation.gallery.title.other"] == "{source} · {count} images"
