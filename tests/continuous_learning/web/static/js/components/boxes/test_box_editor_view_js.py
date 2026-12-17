import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json

from continuous_learning.core.errors import texts

MODULE = ("components", "boxes", "box-editor-view.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
KEYS = ("ui.boxes.describe", "ui.boxes.detail", "ui.boxes.size", "ui.label.source.corrected")
WORDS = json.dumps({key: texts("en")[key] for key in KEYS})


@needs_node
def test_the_frame_of_a_box_is_its_top_left_corner_and_size_in_pixels_of_the_image():
    expression = "framePixels({ width: 640, height: 480 }, { bbox: [0.5, 0.25, 0.2, 0.1] })"
    found = node_json(MODULE, "framePixels", expression)
    assert found == {"x": "320", "y": "120", "width": "128", "height": "48"}


@needs_node
def test_the_name_and_the_row_detail_of_a_box_carry_its_position():
    shown = dom_run(
        MODULE,
        "globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ("
        + WORDS
        + ") });\nawait (await import("
        + I18N_URL
        + """)).setLanguage("en", false);
        const s = { size: { width: 400, height: 200 }, classOf: () => ({ name: "cat" }) };
        const box = { class_id: "c1", source: "corrected", bbox: [0.5, 0.25, 0.25, 0.5] };
        return [mod.describe(s, box), mod.detailText(s, box)];
        """,
    )
    assert shown[0] == "Box, class cat, corrected by you, at 200, 50, 100 by 100 pixels"
    assert shown[1].endswith(", at 200, 50") and shown[1].startswith("100")


@needs_node
def test_the_editor_hands_the_description_and_the_detail_to_the_screen():
    found = dom_run(
        ("components", "boxes", "box-editor-api.js"),
        "return [typeof mod.EDITOR_API.describe, typeof mod.EDITOR_API.detailText];",
    )
    assert found == ["function", "function"]
