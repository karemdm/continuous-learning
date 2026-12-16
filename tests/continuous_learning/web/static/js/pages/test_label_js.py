import json
import re

from tests.continuous_learning.web.page_helpers import read_box_screen, read_component, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_a_type_of_boxes_opens_the_box_editor_with_its_three_tabs():
    page = read_static("js", "pages", "label.js")
    assert 'export const BOX_TYPES = new Set(["detection"]);' in read_static("js", "shell", "types.js")
    assert "mountBoxes(root, project, signal, scope, restart)" in page
    screen = read_box_screen()
    ids = re.findall(
        r'\{ id: "([a-z]+)", label: "ui\.(?:label\.classes|boxes\.shapes\.tab|label\.tab\.info)"', screen
    )
    assert ids == ["classes", "shapes", "info"]
    assert 'canvas.layer("labels")' in screen  # boxes live in the labels layer, so zoom and pan move them


def test_the_label_placeholder_stays_until_the_numbers_are_read():
    """The page shows the shape of the screen, not an empty page, while the summary is read."""
    assert 'startLoading(root.querySelector("#label-loading"), "stage", restart, 0)' in read_static(
        "js", "pages", "label.js"
    )
    hide = '#label-loading").hidden = true;'
    open_scope = read_component("box-open.js").split("export async function openScope(s)")[1]
    load = read_static("js", "components", "label", "label-init.js").split(
        "export async function loadSummary(s)"
    )[1]
    for body in (open_scope.split("export function initReview")[0], load.split("\n}\n")[0]):
        assert body.count(hide) == 2, body  # after the answer, and before the error
        assert body.index("readOpening(") < body.index(hide) < body.index("showLabelError(")
        assert body.rindex(hide) > body.index("showLabelError(")
    assert hide not in read_static("js", "components", "label", "label-screen.js")


def test_label_of_a_segmentation_type_opens_the_workspace_of_shapes_with_the_polygon_tool():
    page = read_static("js", "pages", "label.js")
    assert "BOX_TYPES.has(project.type) || SHAPE_TYPES.has(project.type)" in page
    assert "drawTypeSoon" not in page
    notice = read_static("js", "components", "type-soon.js")
    assert 'page === "label"' not in notice and "ui.type_soon.text.label" not in notice
    tools = read_static("js", "components", "label-tools.js")
    assert "segmentation: SHAPE_TOOLS" in tools and "instance_segmentation" not in tools
    assert '{ id: "polygon", icon: "polygon", label: "ui.label.tool.polygon"' in tools
    screen = read_box_screen()
    assert 'const firstTool = shaped ? "polygon" : DEFAULT_TOOL;' in screen
    assert "s.editor = s.shaped ? createPolygonEditor({" in screen and "shapes: s.shaped" in screen
    # P, M and the walk of the points only in a segmentation type; B only in a type of boxes
    assert '...(s.shaped ? polygonKeys(s) : [{ ...pageKey("box.box")' in screen
    assert "...(s.shaped ? [...segmentKeys(s), ...brushKeys(s), ...drawingKeys(s)] : [])," in screen
    assert "say(known.key)" in screen and 't("ui.boxes.' not in screen
    assert "polygon:" in read_static("js", "shell", "icons.js")
    draw = read_static("js", "components", "draw-mode.js")
    assert 'polygon: "ui.label.tool.polygon_short"' in draw and 'polygon: "polygon"' in draw
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert not {"ui.type_soon.title.label", "ui.type_soon.text.label"} & set(texts)


def test_the_more_button_of_the_header_folds_and_unfolds_its_rows():
    page = read_static("js", "pages", "label.js")
    assert 'root.querySelector("#label-head-more").addEventListener("click"' in page
    toggle = page.split("function toggleHead(root, button)")[1]
    assert 'button.setAttribute("aria-expanded", String(open));' in toggle
    assert 'root.querySelectorAll(".label-head, #label-app")' in toggle
    assert 'q(s, "#label-app").dataset.kind = "classes";' in read_static(
        "js", "components", "label", "label-wire.js"
    )
