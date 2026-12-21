from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

SHAPES = STATIC_DIR.joinpath("js", "components", "shapes").as_uri()

PRELUDE = """
globalThis.CSS = { escape: (v) => String(v) };
const { createState } = await import("__SHAPES__/polygon-state.js");
const calls = { commits: [], selects: [] };
const host = document.createElement("div");
document.body.append(host);
const s = createState({
  host,
  onCommit: (list, kind) => calls.commits.push([list, kind]),
  onSelect: (id) => calls.selects.push(id),
  onHover() {},
  currentClass: () => ({ id: "c1", name: "Car", color: "#f00" }),
  classOf: (id) => ({ id, name: id, color: "#0f0" }),
  digitOf: () => 1,
  maskUrl: (id) => "/m/" + id,
});
s.brush = { active: () => false, hidden: () => null, cancel() {} };
s.sam = { active: () => false };
s.layer = { stored: () => null, render() {} };
""".replace("__SHAPES__", SHAPES)

SURFACE = "mod.buildSurface(s);"
HUD = SURFACE + "mod.buildHud(s);"
OPTIONS = HUD + "mod.buildPolygonOptions(s); mod.wireOptions(s);"


def run(script: str) -> object:
    return dom_run(("components", "shapes", "polygon-dom.js"), PRELUDE + script)


@needs_node
def test_the_surface_holds_the_svg_with_its_hatch_and_groups_and_goes_into_the_host():
    script = (
        SURFACE
        + """
    return {
      inHost: host.contains(s.surface),
      tool: s.surface.dataset.tool,
      svgKids: s.drawing.children.map((c) => c.localName),
      defsKids: s.defs.children.map((c) => c.localName),
      hatchId: s.hatch.getAttribute("id"),
      hatchRects: s.hatch.children.length,
      layers: s.surface.children.map((c) => c.className),
      hidden: [s.swatch.hidden, s.snapMark.hidden],
    };
    """
    )
    result = run(script)
    assert result["inHost"] is True and result["tool"] == "select"
    assert result["svgKids"] == ["defs", "g", "g"]
    assert result["defsKids"] == ["pattern"] and result["hatchRects"] == 2
    assert result["hatchId"].startswith("poly-hatch-")
    assert result["layers"] == [
        "poly-svg",
        "poly-chips",
        "poly-handles",
        "poly-snap",
        "poly-swatch",
        "poly-area",
    ]
    assert result["hidden"] == [True, True]


@needs_node
def test_two_surfaces_name_their_hatch_patterns_differently():
    script = """
    mod.buildSurface(s);
    const other = createState({ host: document.createElement("div") });
    mod.buildSurface(other);
    return [s.hatch.getAttribute("id") === other.hatch.getAttribute("id")];
    """
    assert run(script) == [False]


@needs_node
def test_the_hud_starts_hidden_and_has_the_hint_text_count_and_three_buttons():
    script = (
        HUD
        + """
    return {
      hidden: s.hud.hidden,
      inHint: s.hint.contains(s.hud),
      kids: s.hud.children.map((c) => c.className),
    };
    """
    )
    result = run(script)
    assert result["hidden"] is True and result["inHint"] is True
    assert result["kids"][:2] == ["poly-hud-text", "poly-hud-count"]
    assert [name.split()[-1] for name in result["kids"][2:]] == [
        "poly-hud-remove",
        "poly-hud-close",
        "poly-hud-done",
    ]


@needs_node
def test_the_hud_buttons_remove_the_last_vertex_close_the_polygon_and_finish_the_object():
    script = (
        OPTIONS
        + """
    s.draft = { points: [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]], cursor: null };
    s.removeButton.click();
    const afterRemove = s.draft.points.length;
    s.closeButton.click();
    const closed = [calls.commits.length, calls.commits[0][1], calls.commits[0][0][0].points.length, s.draft];
    const id = s.selectedId;
    s.doneButton.click();
    return [afterRemove, closed, id !== null, s.selectedId, calls.selects.at(-1)];
    """
    )
    assert run(script) == [3, [1, "add", 3, None], True, None, None]


@needs_node
def test_the_polygon_options_have_modes_snap_box_convert_and_a_simplify_slider_that_starts_hidden():
    script = (
        OPTIONS
        + """
    return {
      modes: s.modes.children.map((c) => [c.dataset.mode, c.getAttribute("aria-pressed")]),
      snap: s.snapBox.getAttribute("type"),
      convertHidden: s.convertButton.hidden,
      simplifyHidden: s.simplifyLabel.hidden,
      slider: ["min", "max", "step", "value"].map((name) => s.simplifySlider.getAttribute(name)),
      group: s.polygonOptions.children.map((c) => c.className),
    };
    """
    )
    result = run(script)
    assert result["modes"] == [["add", "true"], ["cut", "false"]]
    assert result["snap"] == "checkbox" and result["convertHidden"] and result["simplifyHidden"]
    assert result["slider"] == ["0", "20", "0.5", "0.5"]
    assert result["group"][0] == "segmented poly-modes"


@needs_node
def test_the_option_buttons_set_the_mode_and_the_snap_flag_and_show_the_slider_value():
    script = (
        OPTIONS
        + """
    s.brush.active = () => false;
    s.cutButton.click();
    const cut = [s.mode, s.cutButton.getAttribute("aria-pressed"), s.addButton.getAttribute("aria-pressed")];
    s.addButton.click();
    s.snapBox.checked = true;
    s.snapBox.dispatchEvent(new Event("change"));
    s.simplifySlider.value = "3.5";
    s.simplifySlider.dispatchEvent(new Event("input"));
    return [cut, s.mode, s.snapEdges, s.simplifyValue.textContent];
    """
    )
    result = run(script)
    assert result[:3] == [["cut", "true", "false"], "add", True]
    assert "3" in result[3] and result[3].endswith("px")
