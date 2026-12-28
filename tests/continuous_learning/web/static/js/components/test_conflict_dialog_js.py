from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "conflict-dialog.js")

SETUP = """
const log = [];
const open = () => mod.openConflict({
  title: "Saved elsewhere", text: "Another tab saved this image.", keepTheirs: "Keep theirs",
  keepMine: "Keep mine", onKeepMine: () => log.push("mine"), onClose: () => log.push("closed"),
});
const dialog = () => document.body.querySelector("dialog");
const buttons = () => [...document.body.querySelectorAll(".dialog-foot .btn")];
const pick = async (label) => {
  buttons().find((b) => b.textContent === label).click();
  await tick();
};
"""


@needs_node
def test_the_dialog_shows_the_title_the_sentence_the_hint_and_the_two_choices_and_no_close_button():
    script = (
        SETUP
        + """
    open();
    return {
      title: document.body.querySelector(".dialog-title").textContent,
      paragraphs: [...dialog().querySelectorAll(".dialog-body p")].map((p) => p.textContent),
      buttons: buttons().map((b) => [b.textContent, b.className]),
      open: dialog().open,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["title"] == "Saved elsewhere"
    assert found["paragraphs"] == ["Another tab saved this image.", "ui.label.conflict.hint"]
    assert found["buttons"] == [
        ["Keep theirs", "btn btn-secondary"],
        ["Keep mine", "btn btn-primary"],
    ]
    assert found["open"] is True


@needs_node
def test_keeping_mine_runs_the_callback_and_closes_the_dialog():
    script = (
        SETUP
        + """
    open();
    await pick("Keep mine");
    return { log, gone: dialog() === null };
    """
    )
    assert dom_run(MODULE, script) == {"log": ["mine", "closed"], "gone": True}


@needs_node
def test_keeping_theirs_closes_without_running_the_callback():
    script = (
        SETUP
        + """
    open();
    await pick("Keep theirs");
    return { log, gone: dialog() === null };
    """
    )
    assert dom_run(MODULE, script) == {"log": ["closed"], "gone": True}


@needs_node
def test_leaving_by_the_x_keeps_what_was_saved_and_still_reports_the_close():
    script = (
        SETUP
        + """
    open();
    dialog().querySelector(".btn-icon").click();
    await tick();
    return { log, gone: dialog() === null };
    """
    )
    assert dom_run(MODULE, script) == {"log": ["closed"], "gone": True}


@needs_node
def test_the_close_callback_is_optional():
    script = (
        SETUP
        + """
    mod.openConflict({ title: "T", text: "x", keepTheirs: "A", keepMine: "B",
      onKeepMine: () => log.push("mine") });
    await pick("B");
    return { log, gone: dialog() === null };
    """
    )
    assert dom_run(MODULE, script) == {"log": ["mine"], "gone": True}


@needs_node
def test_keeping_both_is_the_main_choice_when_it_is_offered():
    script = (
        SETUP
        + """
    mod.openConflict({ title: "T", text: "x", keepTheirs: "A", keepMine: "B",
      keepBoth: { label: "Both", onClick: () => log.push("both") } });
    const shown = buttons().map((b) => [b.textContent, b.className]);
    await pick("Both");
    return { shown, log, gone: dialog() === null };
    """
    )
    assert dom_run(MODULE, script) == {
        "shown": [["A", "btn btn-secondary"], ["B", "btn btn-secondary"], ["Both", "btn btn-primary"]],
        "log": ["both"],
        "gone": True,
    }
