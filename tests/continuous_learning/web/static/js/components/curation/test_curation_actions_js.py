from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts


def test_the_action_bar_is_label_view_role_more_and_exclude_and_pt_says_usar_para_ensinar():
    # one primary, two menus, one destructive; Save as region leaves Regions
    bar = read_static("js", "components", "curation", "curation-actions.js")
    order = [
        "clear,",
        '"ui.curation.label_n"',
        "viewButton(hooks),",
        "role,",
        "more,",
        "excludeMenu(",
    ]
    assert 'text: t("ui.curation.bar.view_images")' in bar
    start = bar.index("const buttons = [")
    places = [bar.index(part, start) for part in order]
    assert places == sorted(places) and "createMenu" not in bar
    assert 'kind: "danger", title: t("ui.curation.bar.exclude_help")' in bar
    for key in ("teach", "measure", "review", "open_images", "save_region", "create_tag"):
        assert f't("ui.curation.bar.{key}_help")' in bar
    pt, en = texts("pt"), texts("en")
    for words in (pt, en):  # one name for the action in Curation and in Data > Images
        assert words["ui.curation.teach_with"] == words["ui.reference.promote.confirm"]
    assert (pt["ui.curation.bar.role"], pt["ui.curation.bar.more"]) == ("Papel", "Mais")
    assert pt["ui.curation.label_n.other"] == "Rotular {count}"
    assert en["ui.curation.show_images"] == "Open in Images"
    assert not [key for key, text in pt.items() if key.startswith("ui.curation") and "exclu" in text.lower()]
    regions = read_static("js", "components", "curation", "curation-regions.js")
    assert "from_selection" not in regions and "ui.curation.region.from_selection" not in pt
    selection = read_static("js", "components", "curation", "curation-selection.js")
    assert "const ticked = s.grid.selectedIds().filter((id) => selected.has(id));" in selection


def test_the_phone_bar_keeps_label_view_and_more_actions_and_moves_the_rest_to_its_menu():
    # on a phone the bar is [×] Label N · View · ⋯, and ⋯ holds Role, More and Exclude
    actions = read_static("js", "components", "curation", "curation-actions.js")
    sheet = 'sheetMenu(t("ui.curation.bar.more_actions"), (panel, close) => fillSheet(s, hooks, panel, close)'
    assert sheet in actions
    assert "...roleItems(s, hooks, notes), ...moreItems(s, hooks, notes)" in actions
    assert "...excludeParts(s, hooks, close)]" in actions
    css = read_static("css", "curation.css")
    assert ".cur-actions .cur-bar-role, .cur-actions .cur-bar-more, .cur-actions .cur-bar-exclude," in css
    assert texts("pt")["ui.curation.bar.more_actions"] == "Mais ações"
    assert texts("en")["ui.curation.bar.view_short"] == "View"
