import json

from tests.continuous_learning.web.page_helpers import (
    needs_node,
    node_json,
    read_label_css,
    read_label_screen,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR


def test_label_keeps_the_auto_learn_setting_in_a_header_bar_with_a_popover_out_of_the_page_flow():
    bar = read_static("js", "components", "auto-learn-bar.js")
    assert (
        "createPopover({ wrapper: element, button, panel, onOpen: fit })" in bar
        and '"aria-haspopup": "dialog"' in bar
    )
    panel = read_static("js", "components", "learn-panel.js")
    # folded (Label): the model line and the row of the setting move into the popover (Models keeps its card)
    assert "createAutoLearnBar({ content: [s.foldRow, s.autoRow.element] })" in panel
    assert "s.autoRow && !s.autoBar ?" in panel and "autoBar: s.autoBar?.element ?? null" in panel
    assert 'id="label-auto"' in (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'q(s, "#label-auto").append(s.learn.autoBar)' in read_label_screen()
    css = read_label_css()
    popover = css[css.index(".auto-pop {") :]
    assert "position: absolute" in popover[: popover.index("}")]  # not part of the page flow
    # opens towards the right of its button: never cut off at the left of the window (#812)
    assert "inset-inline-start: 0;" in popover[: popover.index("}")]
    assert "inset-inline-end" not in popover[: popover.index("}")]
    # under 768 px the popover is a sheet above the bottom bar
    assert ".auto-pop { position: fixed; inset-inline: 0;" in css
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parent.parent / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert {"label", "off", "on", "working", "attention", "set_up"} <= {
            key.rsplit(".", 1)[1] for key in texts if key.startswith("ui.learn.auto.bar.")
        }


def test_the_auto_learn_popover_moves_left_when_the_bar_is_near_the_right_edge():
    """At 1280 px the header wraps and the bar sits at the right: the panel stayed 120 px outside (#889)."""
    bar = read_static("js", "components", "auto-learn-bar.js")
    assert "createPopover({ wrapper: element, button, panel, onOpen: fit })" in bar
    assert "window.innerWidth - margin - panel.offsetWidth - left" in bar
    assert 'getComputedStyle(panel).position === "fixed"' in bar  # the bottom sheet of a phone needs nothing


@needs_node
def test_the_header_bar_says_in_one_word_what_the_setting_is_doing():
    expression = (
        '[barState(null), barState({enabled: false, state: "off"}),'
        ' barState({enabled: true, state: "counting"}),'
        ' barState({enabled: true, state: "running"}), barState({enabled: true, state: "pinned"})]'
    )
    shown = node_json(("components", "auto-learn-bar.js"), "barState", expression)
    assert [item["key"] for item in shown] == [
        "ui.learn.auto.bar.off",
        "ui.learn.auto.bar.off",
        "ui.learn.auto.bar.on",
        "ui.learn.auto.bar.working",
        "ui.learn.auto.bar.attention",
    ]
    assert [item["attention"] for item in shown] == [False, False, False, False, True]
