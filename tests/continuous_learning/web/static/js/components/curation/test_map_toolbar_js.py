import re

from tests.continuous_learning.web.page_helpers import DOCS, needs_node, node_json, read_static

from continuous_learning.core.errors import texts


@needs_node
def test_the_map_keys_pick_a_tool_zoom_fit_and_list_the_keys():
    # issue #1421 (toolbar): V B L H, Space, 0, + and -, ? on the focused map; other keys do nothing
    code = """[
      "v", "B", "l", "h", " ", "0", "+", "=", "-", "?", "x",
    ].map((key) => keyAction({ key })).concat([keyAction({ key: "b", ctrlKey: true })])"""
    found = node_json(("components", "curation", "map-toolbar.js"), "keyAction", code)
    assert found == [
        "tool:click",
        "tool:box",
        "tool:lasso",
        "tool:pan",
        "pan-hold",
        "fit",
        "zoom-in",
        "zoom-in",
        "zoom-out",
        "shortcuts",
        None,
        None,
    ]


def test_the_map_toolbar_has_three_groups_and_map_options_holds_the_layout():
    # issue #1421 (toolbar): Clear selection leaves the toolbar for the x of the action bar
    toolbar = read_static("js", "components", "curation", "map-toolbar.js").replace("\r\n", "\n")
    assert "m.toolbar.replaceChildren(tools, view, group);" in toolbar
    options = toolbar[toolbar.index("function paintOptions(") :]
    options = options[: options.index("\n}\n")]
    for key in ("ui.curation.map.layout", "ui.curation.map.recompute", "ui.curation.map.install"):
        assert key in options
    assert "ui.curation.map.clear" not in toolbar
    map_js = read_static("js", "components", "curation", "curation-map.js")
    assert (
        "layoutLine" not in map_js and "mapKeyDown(m, event)" in map_js and "buildZoomControls(m)" in map_js
    )
    assert "ui.curation.map.clear" in read_static("js", "components", "curation", "curation-actions.js")


def test_the_show_clusters_switch_hides_hulls_numbers_and_chips_and_is_kept_per_project():
    toolbar = read_static("js", "components", "curation", "map-toolbar.js")
    assert 'role: "switch"' in toolbar and "`curation_clusters.${projectId}`" in toolbar
    assert (
        'c: "clusters", C: "clusters"' in toolbar and '["C", t("ui.curation.map.show_clusters")]' in toolbar
    )
    render = read_static("js", "components", "curation", "map-render.js").replace("\r\n", "\n")
    assert "if (m.showClusters !== false) {\n    drawClusters(ctx, m, palette);" in render
    map_js = read_static("js", "components", "curation", "curation-map.js")
    assert "m.clusterList.hidden = !m.showClusters;" in map_js and "ui.curation.map.clusters_hidden" in map_js


def test_the_docs_list_the_same_map_shortcuts_as_the_question_mark_of_the_map():
    # issue #1421 (docs): the shortcuts of UX.md and the pt guide match the "?" of the Curation map
    toolbar = read_static("js", "components", "curation", "map-toolbar.js")
    body = toolbar[toolbar.index("export function mapShortcuts()") :]
    body = body[: body.index("];")]
    rows = re.findall(r'\[(?:"([^"]+)"|t\("([^"]+)"\)), t\("([^"]+)"\)\]', body)
    assert len(rows) == 11
    for doc, lang in (("UX.md", "en"), ("GUIA.pt-BR.md", "pt")):
        words = texts(lang)
        text = (DOCS / doc).read_text(encoding="utf-8")
        for key, key_text, action in rows:
            assert f"| `{key or words[key_text]}` | {words[action]} |" in text, (doc, key or key_text)
    ux = (DOCS / "UX.md").read_text(encoding="utf-8")
    assert '*saved filters* ("filtros salvos"' in ux and '*gallery* ("galeria")' in ux
    assert '*Show clusters* ("Mostrar clusters"' in ux and "the tiles scroll sideways" not in ux
    guide = (DOCS / "GUIA.pt-BR.md").read_text(encoding="utf-8")
    assert "## A janela Curadoria" in guide and "**Filtros salvos**" in guide
