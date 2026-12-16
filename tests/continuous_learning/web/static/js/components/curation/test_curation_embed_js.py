from tests.continuous_learning.web.page_helpers import read_static


def test_the_map_has_one_empty_state_before_the_images_are_embedded():
    embed = read_static("js", "components", "curation", "curation-embed.js")
    assert 'icon("layers")' in embed and 't("ui.curation.map.empty_lead")' in embed
    assert 't("ui.curation.map.empty_note")' in embed
    for name in ("curation-groups.js", "curation-lists.js"):
        script = read_static("js", "components", "curation", name)
        assert "embedBlock" not in script and "embedNote()" in script  # one Embed button, on the map
    curation = read_static("js", "components", "curation", "curation.js")
    assert "s.side.hidden = bare;" in curation and "s.search.element.hidden = bare;" in curation
    assert "embed: () =>" not in curation
    script = read_static("js", "components", "curation", "curation-map.js")
    assert "m.toolbar.hidden = !ready;" in script
    css = read_static("css", "curation.css")
    assert ".cur-side[hidden] { display: none; }" in css
