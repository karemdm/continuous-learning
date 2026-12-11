"""Every dialog footer ends with its primary button (#1173, docs/UX.md 5.2).

`openDialog` puts the Close text button before the actions, the callers list the primary action last, and
the two import previews (labelled dataset and boxes) share one footer: Back at the start, the import last,
no Close.
"""

from pathlib import Path

JS = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web" / "static" / "js"


def test_close_is_appended_before_the_actions():
    text = (JS / "shell" / "dialog.js").read_text(encoding="utf-8")
    assert text.index("foot.append(closeText)") < text.index("for (const item of actions)")


def test_the_two_import_previews_have_the_same_footer():
    for name in ("labeled-preview.js", "boxes/boxes-dialog-preview.js"):
        text = (JS / "components" / name).read_text(encoding="utf-8")
        start = text.index("export function openPreview")
        block = text[start : text.index("});", start)]
        assert "closeButton: false" in block, name
        assert 'kind: "secondary", start: true' in block, name
        assert block.index('kind: "secondary"') < block.index('kind: "primary"'), name


def test_the_class_in_use_dialog_lists_its_primary_last():
    text = (JS / "components" / "class-panel.js").read_text(encoding="utf-8")
    assert "actions.unshift(" not in text
