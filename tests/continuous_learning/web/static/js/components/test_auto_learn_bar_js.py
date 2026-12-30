# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import (
    needs_node,
    node_json,
    read_label_css,
    read_label_screen,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "auto-learn-bar.js")

BAR = """
globalThis.getComputedStyle = (node) => node.style;
const row = document.createElement("div");
const bar = mod.createAutoLearnBar({ content: [row] });
document.body.append(bar.element);
const button = bar.element.querySelector("button");
const panel = bar.element.querySelector(".auto-pop");
"""


def test_label_keeps_the_auto_learn_bar_in_its_header_with_the_popover_out_of_the_page_flow():
    panel = read_static("js", "components", "learn-panel.js")
    # folded (Label): the model line and the row of the setting move into the popover (Models keeps its card)
    assert "createAutoLearnBar({ content: [s.foldRow, s.autoRow.element] })" in panel
    assert "s.autoRow && !s.autoBar ?" in panel and "autoBar: s.autoBar?.element ?? null" in panel
    assert 'id="label-auto"' in (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'q(s, "#label-auto").append(s.learn.autoBar)' in read_label_screen()
    css = read_label_css()
    popover = css[css.index(".auto-pop {") :]
    assert "position: absolute" in popover[: popover.index("}")]  # not part of the page flow
    # opens towards the right of its button: never cut off at the left of the window
    assert "inset-inline-start: 0;" in popover[: popover.index("}")]
    assert "inset-inline-end" not in popover[: popover.index("}")]
    # under 768 px the popover is a sheet above the bottom bar
    assert ".auto-pop { position: fixed; inset-inline: 0;" in css
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parent.parent / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert {"label", "label_first", "off", "on", "working", "attention", "set_up"} <= {
            key.rsplit(".", 1)[1] for key in texts if key.startswith("ui.learn.auto.bar.")
        }


@needs_node
def test_the_auto_learn_bar_keeps_its_room_opens_a_dialog_popover_and_hides_without_a_setting():
    shown = dom_run(
        MODULE,
        BAR
        + """
        const out = { hidden: bar.element.hidden, popup: button.getAttribute("aria-haspopup"), hint: button.title };
        out.pending = bar.element.classList.contains("is-pending");
        bar.update({ enabled: true, state: "pinned" });
        out.read = bar.element.classList.contains("is-pending");
        button.click();
        out.open = [panel.hidden, button.getAttribute("aria-expanded"), panel.contains(row)];
        out.state = bar.element.querySelector(".auto-bar-state").className;
        bar.update(null);
        out.closed = [bar.element.hidden, panel.hidden];
        return out;
        """,
    )
    # before the state is read the line keeps its room unseen, so the header does not move when it arrives
    assert shown["hidden"] is False and shown["pending"] is True and shown["read"] is False
    assert shown["popup"] == "dialog"
    assert shown["hint"] == "ui.learn.auto.bar.hint"  # what the setting does, before it is opened
    assert shown["open"] == [False, "true", True]
    assert "is-attention" in shown["state"]
    assert shown["closed"] == [True, True]


@needs_node
def test_the_header_bar_drops_the_again_before_the_first_learning():
    shown = dom_run(
        MODULE,
        BAR
        + """
        const label = () => bar.element.querySelector(".auto-bar-label").textContent;
        bar.update({ enabled: false, every: 20, state: "off", first: true });
        const first = label();
        bar.update({ enabled: false, every: 20, state: "off", first: false });
        return [first, label()];
        """,
    )
    assert shown == ["ui.learn.auto.bar.label_first", "ui.learn.auto.bar.label"]


@needs_node
def test_the_auto_learn_popover_moves_left_when_the_bar_is_near_the_right_edge():
    """At 1280 px the header wraps and the bar sits at the right: the panel stayed 120 px outside."""
    shown = dom_run(
        MODULE,
        BAR
        + """
        let position = "absolute";
        globalThis.getComputedStyle = () => ({ position });
        bar.update({ enabled: false });
        bar.element.rect = { left: 1100, width: 200 };
        panel.rect = { width: 360 };
        button.click();
        const right = panel.style.insetInlineStart;
        button.click();
        bar.element.rect = { left: 100, width: 200 };
        button.click();
        const left = panel.style.insetInlineStart;
        button.click();
        position = "fixed";  // the bottom sheet of a phone needs nothing
        button.click();
        return [right, left, panel.style.insetInlineStart];
        """,
    )
    assert shown == ["-196px", "0px", ""]


@needs_node
def test_the_header_bar_says_in_one_word_what_the_setting_is_doing():
    expression = (
        '[barState(null), barState({enabled: false, state: "off"}),'
        ' barState({enabled: true, state: "counting"}),'
        ' barState({enabled: true, state: "running"}), barState({enabled: true, state: "pinned"})]'
    )
    shown = node_json(MODULE, "barState", expression)
    assert [item["key"] for item in shown] == [
        "ui.learn.auto.bar.off",
        "ui.learn.auto.bar.off",
        "ui.learn.auto.bar.on",
        "ui.learn.auto.bar.working",
        "ui.learn.auto.bar.attention",
    ]
    assert [item["attention"] for item in shown] == [False, False, False, False, True]
