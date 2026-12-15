import json

from tests.continuous_learning.web.page_helpers import read_label_css, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_auto_learn_block_is_one_box_and_long_class_lists_fold_into_a_plus_n_popover():
    row = read_static("js", "components", "auto-learn-row.js")
    assert "createPopover" in row and "ui.learn.auto.info" in row and "ui.learn.auto.on" not in row
    chips = read_static("js", "components", "train-panel.js")
    assert "MAX_CHIPS = 12" in chips and 'class: "chips-more-button"' in chips
    label = read_label_css()
    assert "inline-size: 96px" in label[label.index(".auto-every {") :].splitlines()[0]
    assert ".auto-pop .auto-row {" not in label  # one box, the same in the popover and in Models
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parent.parent / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert "ui.learn.auto.on" not in texts and "ui.models.train.more_classes.other" in texts


def test_the_auto_learn_number_is_saved_when_it_is_left_not_on_every_keystroke():
    row = read_static("js", "components", "auto-learn-row.js")
    assert 's.input.addEventListener("input", () => typing(s));' in row
    assert 's.input.addEventListener("change", () => changed(s));' in row
    typing = row[row.index("function typing(s)") : row.index("function changed(")]
    assert "timer = window.setTimeout" not in typing and "validEvery(s);" in typing
