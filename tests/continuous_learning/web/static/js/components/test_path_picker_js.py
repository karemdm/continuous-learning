import json
import re

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_every_path_field_of_the_import_dialogs_has_the_browse_picker():
    # issue #1286: a Browse button beside each path, an in-app picker served by /api/browse
    picker = read_static("js", "components", "path-picker.js")
    assert "/api/browse?" in picker and "ui.browse.button" in picker
    assert 'dispatchEvent(new Event("input"' in picker
    for name in ("folder-dialog.js", "labeled-dialog.js", "boxes/boxes-dialog-source.js"):
        source = read_static("js", "components", *name.split("/"))
        assert "createPathPicker(" in source and ".panel" in source, name
    boxes = read_static("js", "components", "boxes", "boxes-dialog-source.js")
    picks = 'masks: "folder", voc: "folder", labelme: "folder" }'
    assert 'PICK_MODE = { coco: "json", cvat: "xml", yolo: "folder", ' + picks in boxes
    assert "picker.setMode(state.kind)" in read_static("js", "components", "labeled-dialog.js")


def test_the_picker_is_a_factory_with_one_state_object_and_no_nested_named_functions():
    picker = read_static("js", "components", "path-picker.js")
    assert "const s = {" in picker and "\n  function " not in picker and "\n    function " not in picker
    for language in ("en", "pt"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        for key in re.findall(r'"(ui\.browse\.[a-z_]+)"', picker):
            assert key in words, (language, key)
