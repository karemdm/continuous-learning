from tests.continuous_learning.web.page_helpers import read_static


def test_the_image_area_is_an_application_described_by_its_keys_in_every_language():
    build = read_static("js", "components", "boxes", "box-build.js")
    stage = build[build.index("export function buildStage(s)") :]
    assert 'setAttribute("role", "application")' in stage
    assert 'setAttribute("aria-describedby", "label-canvas-keys")' in stage
    assert 'id: "label-canvas-keys"' in stage
    names = build[build.index("function paintCanvasName(s)") :]
    assert 's.canvasKeys.textContent = s.say("ui.boxes.canvas_keys")' in names
    language = build[build.index("export function paintLanguage(s)") :]
    assert "paintCanvasName(s);" in language[: language.index("\n}")]
