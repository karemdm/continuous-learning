from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import DOCS, WIDGET_KEYS, needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "curation", "map-toolbar.js")


@needs_node
def test_the_map_keys_pick_a_tool_zoom_fit_and_list_the_keys():
    # V B L H, Space, 0, + and -, ? on the focused map, by the physical key (a Russian layout types м for V);
    # other keys, Ctrl + B and a key typed in a field do nothing
    found = dom_run(
        MODULE,
        WIDGET_KEYS
        + """
        const field = document.createElement("input");
        const presses = [
          keyPress("KeyV", "м"), keyPress("KeyB", "и"), keyPress("KeyL", "l"), keyPress("KeyH", "h"),
          keyPress("Space", " "), keyPress("Numpad0", "0"), keyPress("Equal", "+", { shiftKey: true }),
          keyPress("Equal", "="), keyPress("Minus", "-"), keyPress("Slash", "?", { shiftKey: true }),
          keyPress("KeyX", "x"), keyPress("KeyB", "b", { ctrlKey: true }),
          keyPress("KeyV", "v", { target: field }),
        ];
        return presses.map((event) => mod.keyAction(event));
        """,
    )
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
        None,
    ]


@needs_node
def test_a_map_key_changed_in_settings_works_and_the_list_shows_it():
    found = dom_run(
        MODULE,
        WIDGET_KEYS
        + """
        hotkeys.setKey("map.lasso", "KeyQ");
        const rows = mod.mapShortcuts();
        const q = mod.keyAction(keyPress("KeyQ", "q"));
        return { q, l: mod.keyAction(keyPress("KeyL", "l")), row: rows[2][0] };
        """,
    )
    assert found == {"q": "tool:lasso", "l": None, "row": "Q"}


SETUP = (
    WIDGET_KEYS
    + """
const calls = [];
const make = (over = {}) => {
  const m = {
    project: { id: "p1" },
    toolbar: document.createElement("div"),
    tool: "click",
    colorBy: "class",
    showClusters: mod.clustersShown("p1"),
    focusCluster: 3,
    data: { ready: true, method: "pca", fresh: false, umap: { installable: true }, clustering: null },
    size: { width: 400, height: 300 },
    view: { cx: 0, cy: 0, zoom: 1 },
    hooks: { repaint: () => calls.push("repaint") },
    onClusters: () => calls.push("clusters"),
    ...over,
  };
  mod.buildToolbar(m, {
    recompute: () => calls.push("recompute"),
    install: () => calls.push("install"),
    cluster: () => calls.push("cluster"),
  });
  m.zoomControls = mod.buildZoomControls(m);
  return m;
};
const CODES = { b: "KeyB", C: "KeyC", x: "KeyX", " ": "Space", 0: "Digit0", "+": "Equal", "?": "Slash" };
const press = (m, key, extra = {}) => {
  const shiftKey = key === "+" || key === "?";
  const preventDefault = () => calls.push(`prevent:${key}`);
  const event = keyPress(CODES[key], key, { shiftKey, preventDefault, ...extra });
  mod.mapKeyDown(m, event);
};
"""
)


@needs_node
def test_the_map_toolbar_has_three_groups_and_the_clear_selection_is_not_among_them():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const m = make();
        return {
          groups: m.toolbar.children.map((group) => group.className),
          tools: m.toolbar.querySelectorAll(".cur-tool").map((b) => b.getAttribute("data-tool")),
          clear: m.toolbar.querySelectorAll(".cur-clear").length,
        };
        """,
    )
    assert found["groups"] == [
        "cur-toolgroup cur-tools",
        "cur-toolgroup cur-view",
        "cur-toolgroup cur-mapgroup",
    ]
    assert found["tools"] == ["click", "box", "lasso", "pan"] and found["clear"] == 0


@needs_node
def test_map_options_hold_recompute_and_install_with_what_it_gives_and_run_what_is_chosen():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const m = make();
        const group = m.toolbar.querySelector(".cur-mapgroup");
        const opener = group.querySelectorAll("button")[0];
        opener.click();
        await tick();
        const panel = group.querySelector(".cur-options");
        const lines = panel.querySelectorAll(".cur-options-line").map((p) => p.textContent);
        const items = panel.querySelectorAll(".popover-item");
        const names = items.map((item) => item.textContent);
        items[0].click();
        return { lines, names, calls, hasClustering: panel.querySelectorAll(".cur-clustering").length };
        """,
    )
    # a PCA layout has no line of its own: the install item says what it gives
    assert "ui.curation.map.layout" not in found["lines"]
    assert found["names"][0] == "ui.curation.map.recompute"
    assert found["names"][1] == "ui.curation.map.installui.curation.map.layout_help"
    assert found["calls"] == ["recompute"] and found["hasClustering"] == 1


@needs_node
def test_an_open_map_options_panel_follows_the_map_job():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const m = make();
        const group = m.toolbar.querySelector(".cur-mapgroup");
        group.querySelectorAll("button")[0].click();
        await tick();
        const panel = group.querySelector(".cur-options");
        const recompute = () => panel.querySelectorAll(".popover-item")[0];
        const isLayout = (p) => p.textContent === "ui.curation.map.layout";
        const layoutLines = () => panel.querySelectorAll(".cur-options-line").filter(isLayout).length;
        m.updating = true;
        mod.refreshOptions(m);
        const running = { off: recompute().disabled, why: recompute().textContent, layout: layoutLines() };
        m.updating = false;
        m.data = { ...m.data, method: "umap", fresh: true, umap: { installable: false } };
        mod.refreshOptions(m);
        return { running, layout: layoutLines(), items: panel.querySelectorAll(".popover-item").length };
        """,
    )
    assert found["running"]["off"] is True and "ui.curation.map.updating" in found["running"]["why"]
    assert found["running"]["layout"] == 0 and found["layout"] == 1  # the layout line comes with the UMAP map
    assert found["items"] == 1  # Install UMAP layout is gone


@needs_node
def test_the_show_clusters_switch_is_kept_per_project_and_tells_the_screen():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const m = make();
        const before = [mod.clustersShown("p1"), mod.clustersShown("p2")];
        m.toolbar.querySelector(".cur-switch").click();
        mod.syncToolbar(m);
        const after = [mod.clustersShown("p1"), mod.clustersShown("p2")];
        const checked = m.toolbar.querySelector(".cur-switch").getAttribute("aria-checked");
        press(m, "C");
        return { before, after, checked, now: m.showClusters, focus: m.focusCluster, calls };
        """,
    )
    assert found["before"] == [True, True] and found["after"] == [False, True]
    assert found["checked"] == "false" and found["now"] is True and found["focus"] is None
    assert found["calls"] == ["repaint", "clusters", "prevent:C", "repaint", "clusters"]


@needs_node
def test_the_map_keys_change_the_tool_fit_the_view_and_hold_the_pan_while_space_is_down():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const m = make();
        press(m, "b");
        const box = m.tool;
        press(m, " ");
        const held = [m.tool, m.heldTool];
        mod.mapKeyUp(m, keyPress("Space", " "));
        const back = [m.tool, m.heldTool];
        m.view = { cx: 5, cy: 5, zoom: 4 };
        press(m, "0");
        const fitted = m.view.zoom;
        press(m, "+");
        const zoomed = m.view.zoom > fitted;
        press(m, "x");
        return { box, held, back, fitted, zoomed, ignored: calls.filter((c) => c === "prevent:x").length };
        """,
    )
    assert found["box"] == "box" and found["held"] == ["pan", "box"] and found["back"] == ["box", None]
    assert found["fitted"] == 1 and found["zoomed"] is True and found["ignored"] == 0


@needs_node
def test_the_question_mark_opens_the_list_of_keys_with_one_row_per_shortcut():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const m = make();
        press(m, "?");
        const wrapper = m.zoomControls.querySelector(".cur-keys");
        return {
          open: m.shortcuts.isOpen(),
          keys: wrapper.querySelectorAll("kbd").map((k) => k.textContent),
          buttons: m.zoomControls.querySelectorAll("button").length,
        };
        """,
    )
    assert found["open"] is True and len(found["keys"]) == 11 and found["keys"][-1] == "Esc"


@needs_node
def test_the_docs_list_the_same_map_shortcuts_as_the_question_mark_of_the_map():
    # the shortcuts of UX.md and the pt guide match the "?" of the Curation map
    rows = dom_run(MODULE, WIDGET_KEYS + "return mod.mapShortcuts().map(([key, text]) => [key, text]);")
    assert len(rows) == 11
    for doc, lang in (("UX.md", "en"), ("GUIA.pt-BR.md", "pt")):
        words = texts(lang)
        text = (DOCS / doc).read_text(encoding="utf-8")
        for key, action in rows:
            shown = words[key] if key.startswith("ui.") else key
            assert f"| `{shown}` | {words[action]} |" in text, (doc, key)
    ux = (DOCS / "UX.md").read_text(encoding="utf-8")
    assert '*saved filters* ("filtros salvos"' in ux and '*gallery* ("galeria")' in ux
    assert '*Show clusters* ("Mostrar clusters"' in ux and "the tiles scroll sideways" not in ux
    guide = (DOCS / "GUIA.pt-BR.md").read_text(encoding="utf-8")
    assert "## A janela Curadoria" in guide and "**Filtros salvos**" in guide
