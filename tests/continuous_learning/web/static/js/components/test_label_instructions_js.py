from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_button_is_hidden_without_instructions():
    script = read_static("js", "components", "label-instructions.js")
    assert 'button.hidden = text === ""' in script


def test_the_instructions_open_once_per_version_of_the_text():
    script = read_static("js", "components", "label-instructions.js")
    assert "const key = `instructions-seen.${project.id}`" in script
    assert "if (readSetting(key) !== seen)" in script
    assert "writeSetting(key, seen)" in script


def test_label_mounts_the_button_for_every_type():
    page = read_static("js", "pages", "label.js")
    mount = page.index('mountInstructions(root.querySelector("#label-instructions"), project, signal)')
    assert mount < page.index("return drawn ? mountBoxes")
    template = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="label-instructions"' in template
