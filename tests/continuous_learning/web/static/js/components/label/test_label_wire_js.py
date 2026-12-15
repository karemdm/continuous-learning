from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_shift_m_is_free_on_every_label_screen():
    # the Flag key never takes a key the Label screens already use (M alone, F and Shift + F keep it)
    label = read_static("js", "components", "label", "label-wire.js")
    boxes = read_static("js", "components", "boxes", "box-shortcuts.js")
    for keys in (label, boxes):
        assert keys.count('keyMatch("label.flag"') == 0
    assert 'pageKey("label.where")' in label
    assert '{ ...pageKey("box.mode")' in boxes  # `codes` needs Shift up


def test_c_is_free_on_every_label_screen():
    # Confirm of "Check labels" never takes a key a Label screen or the app already uses
    # (Ctrl + C stays copy): C is used once per screen, only while checking
    label = read_static("js", "components", "label", "label-wire.js")
    boxes = read_static("js", "components", "boxes", "box-shortcuts.js")
    key = '...keyMatch("label.confirm", () => isChecking(s))'
    assert label.count('"label.confirm"') == 1 and key in label
    assert boxes.count('"label.confirm"') == 1 and key in boxes
    assert boxes.index(key) < boxes.index("flagKey(s),")
    scripts = (STATIC_DIR / "js").rglob("*.js")
    users = {path.name for path in scripts if '"label.confirm"' in path.read_text(encoding="utf-8")}
    assert users == {
        "label-wire.js",
        "box-shortcuts.js",
        "key-catalog.js",
    }  # nor the polygon, brush and app keys
