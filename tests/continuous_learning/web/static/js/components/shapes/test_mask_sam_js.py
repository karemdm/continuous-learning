import json
import re

from tests.continuous_learning.web.page_helpers import (
    read_box_screen,
    read_polygon_editor,
    read_shapes_group,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR


def test_click_to_segment_is_a_tool_of_the_segmentation_types_with_its_keys_and_texts():
    sam = read_shapes_group("sam")
    editor = read_polygon_editor()
    screen = read_box_screen()
    assert "createMaskSam(" in editor and "segment: segmentService(s)," in screen
    assert "s.editor.segmentImage?.(image.id, s.queue.itemAt(index + 1)?.id ?? null);" in screen
    assert 'window.addEventListener("pagehide", () => closeSegment(s), { signal });' in screen
    assert 'navigator.sendBeacon?.("/api/ml/sam/close")' in screen
    # a label of the person is never changed: an accepted mask is a new object
    assert "const list = [...s.host.shapes(), made];" in sam and "semantic" not in sam
    assert 'source: "human"' in sam
    # "Best guess" only when the server rated every candidate (best is null otherwise)
    assert "if (index === s.best) {" in sam
    draw = read_static("js", "components", "draw-mode.js")
    assert 'segment: "ui.label.tool.segment_short"' in draw and 'segment: "segment"' in draw
    assert "segment:" in read_static("js", "shell", "icons.js")
    css = read_static("css", "overlays.css")
    assert ".sam-marker.is-negative::before" in css and "var(--prompt-box)" in css
    assert "--ok" not in css.split("click-to-segment (components/shapes/mask-sam.js")[1]
    assert "--danger" not in css.split("click-to-segment (components/shapes/mask-sam.js")[1]
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert texts["en"]["ui.sam.best"] == "Best guess" and texts["pt"]["ui.sam.best"] == "Melhor palpite"
    assert texts["en"]["ui.sam.hud.alt"] == "Alt+click: add −"
    for key in re.findall(r'"(ui\.(?:sam|label\.tool\.segment)[a-z_.]*)"', sam + editor + screen + draw):
        assert all(key in found or f"{key}.other" in found for found in texts.values()), key


def test_click_to_segment_says_when_the_next_image_is_ready_and_offers_the_region_suggestion():
    sam = read_shapes_group("sam")
    screen = read_box_screen()
    review = read_shapes_group("review")
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    # the tick is for the tool on screen only, and it is said once per change
    assert "const now = active(s) && s.nextId !== null && s.ready.has(s.nextId);" in sam
    assert "if (now !== s.nextShown) {" in sam
    assert 'id="label-next-ready" class="label-next-ready" role="status"' in page
    assert "onNextReady: (on) => paintNextReady(s, on)," in screen
    # the link shows only for an image with a suggested region, and accepting goes on with the brush
    assert "s.regionButton.hidden = !s.host.hasRegion();" in sam
    assert 'hasRegion: () => s.review.list().some((item) => item.kind === "region"),' in screen
    assert "if (s.review.acceptRegion()) {" in screen and 'setTool(s, "brush");' in screen
    assert 'reachable(s).find((item) => item.kind === "region")' in review
    assert "editor.refreshSegment?.();" in screen
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert texts["en"]["ui.sam.next_ready"] == "Next image ready"
    assert texts["pt"]["ui.sam.next_ready"] == "Próxima imagem pronta"
    assert texts["en"]["ui.sam.region.use"] == "Use the region suggestion, then fix with the brush"
    assert texts["pt"]["ui.sam.region.use"] == "Usar a sugestão de região e corrigir com o pincel"
    for key in ("ui.sam.next_ready", "ui.sam.region.use", "ui.sam.region.hint", "ui.sam.region.done"):
        assert key in sam + screen
