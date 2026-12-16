from tests.continuous_learning.web.page_helpers import read_static


def test_the_palette_opens_as_a_light_panel_with_the_kind_only_when_the_list_mixes_kinds():
    code = read_static("js", "shell", "palette.js")
    assert 'initialFocus: ".palette-input", closeButton: false });' in code
    assert 'dialog.element.classList.add("dialog-palette");' in code
    assert 'dialog.element.querySelector(".dialog-head .btn")?.remove();' in code
    assert "const mixed = new Set(p.shown.map((item) => item.kind)).size > 1;" in code
    assert 'mixed ? el("span", { class: "palette-kind muted"' in code
    assert 'p.status.classList.toggle("sr-only", p.shown.length > 0);' in code
    css = read_static("css", "shell.css")
    assert ".dialog-palette .dialog-head, .dialog-palette .dialog-foot { display: none; }" in css
