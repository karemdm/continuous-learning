# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_css

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "auto-learn-row.js")

ROW = """
const saves = [];
globalThis.fetch = async (url, init = {}) => {
  saves.push([String(url), init.method, JSON.parse(init.body)]);
  return { ok: true, status: 200, json: async () => ({}), headers: new Headers() };
};
const row = mod.createAutoLearnRow({ base: "/api/projects/p1", signal: new AbortController().signal, onSaved() {}, onOpenVersions() {}, onLearnOnce() {} });
document.body.append(row.element);
row.update({ enabled: true, every: 20, state: "counting", count: 3 });
const input = row.element.querySelector("input");
const wait = (ms) => new Promise((done) => setTimeout(done, ms));
"""


@needs_node
def test_the_auto_learn_block_is_one_box_with_an_info_popover():
    shown = dom_run(
        MODULE,
        ROW
        + """
        const tip = row.element.querySelector(".auto-info");
        const help = row.element.querySelector(".auto-help");
        tip.click();
        const out = { label: tip.getAttribute("aria-label"), open: !help.hidden, rows: row.element.querySelectorAll(".auto-row").length + Number(row.element.classList.contains("auto-row")) };
        return out;
        """,
    )
    assert shown == {"label": "ui.learn.auto.info", "open": True, "rows": 1}


def test_the_auto_learn_box_has_one_style_and_its_words_exist():
    label = read_label_css()
    assert "inline-size: 96px" in label[label.index(".auto-every {") :].splitlines()[0]
    assert ".auto-pop .auto-row {" not in label  # one box, the same in the popover and in Models
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parent.parent / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert "ui.learn.auto.on" not in texts and "ui.models.train.more_classes.other" in texts


@needs_node
def test_the_auto_learn_number_is_saved_when_it_is_left_not_on_every_keystroke():
    shown = dom_run(
        MODULE,
        ROW
        + """
        input.value = "3";
        input.dispatchEvent(new Event("input"));
        const invalid = input.getAttribute("aria-invalid");
        input.value = "35";
        input.dispatchEvent(new Event("input"));
        await wait(500);
        const whileTyping = saves.length;
        input.dispatchEvent(new Event("change"));
        await wait(500);
        return { invalid, whileTyping, saves };
        """,
    )
    assert shown["invalid"] == "true" and shown["whileTyping"] == 0
    assert shown["saves"] == [["/api/projects/p1/auto-learn", "PUT", {"enabled": True, "every": 35}]]
