import re

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts


@needs_node
def test_a_view_keeps_the_filters_of_the_data_page_and_matches_them_again():
    # issue #1315: a view keeps the segment, the classes, the tags and the search; another filter leaves it
    expression = """(() => {
        const s = {filter: {kind: "status", classIds: ["c2", "c1"], status: ["complete"]},
            tags: {names: ["Night"], mode: "any"}, nameText: "train"};
        const kept = filterOfPage(s);
        const again = {...kept, class_ids: ["c1", "c2"], tags: ["night"]};
        return [kept, sameViewFilter(kept, again), sameViewFilter(kept, {...kept, search: "other"})];
    })()"""
    assert node_json(("components", "data", "data-views.js"), "filterOfPage, sameViewFilter", expression) == [
        {
            "kind": "labeled",
            "class_ids": ["c2", "c1"],
            "level": None,
            "include_reference": False,
            "tags": ["Night"],
            "tag_mode": "any",
            "search": "train",
        },
        True,
        False,
    ]


def test_tags_and_saved_filters_explain_themselves_and_pt_says_filtros_salvos():
    # issue #1421 (Tags and Views): "Views" read as a screen in pt; neither control said what it does
    pt, en = texts("pt"), texts("en")
    assert (pt["ui.views.button"], en["ui.views.button"]) == ("Filtros salvos", "Saved filters")
    assert pt["ui.views.tooltip"] == "Guarde os filtros atuais com um nome e volte a eles com um clique."
    assert en["ui.tags.tooltip"].startswith("Mark images with your own words (e.g. night, batch 3)")
    assert pt["ui.views.empty"].startswith("Nenhum filtro salvo. Escolha estado, classe, tags ou busca")
    assert pt["ui.tags.no_selection"] == "Selecione imagens para dar uma tag."
    assert pt["ui.curation.region.tag_hint"].startswith("Uma região é uma área do mapa")
    for lang in (pt, en):
        views = [key for key in lang if key.startswith(("ui.views.", "error.view_"))]
        assert not [key for key in views if re.search(r"\bviews?\b", lang[key], re.IGNORECASE)]
    views = read_static("js", "components", "data", "data-views.js")
    assert 's.viewsButton.title = t("ui.views.tooltip");' in views
    assert "s.viewsPanel.replaceChildren(help, list," in views and 'text: t("ui.views.help")' in views
    tag_filter = read_static("js", "components", "tag-filter.js")
    assert '"data-i18n-title": "ui.tags.tooltip"' in tag_filter
    assert "s.panel.replaceChildren(help, el(" in tag_filter and "s.panel.replaceChildren(\n    help," in (
        tag_filter.replace("\r\n", "\n")
    )
    tags = read_static("js", "components", "data", "data-tags.js")
    assert 'id: "selection-tags", title: t("ui.tags.tooltip"), "data-i18n-title": "ui.tags.tooltip"' in tags
    assert 'text: t("ui.tags.no_selection")' in tags
    regions = read_static("js", "components", "curation", "curation-regions.js")
    assert 't("ui.curation.region.tag_hint")' in regions
    css = read_static("css", "tags.css")
    assert "#data-class-filters .data-views, #data-class-filters .tag-filter { position: static; }" in css
