from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "review-levels.js")

BAR = """
const levels = ["likely", "uncertain"];
const told = [];
const painted = [];
const s = {
  shownLevels: new Set(levels),
  levelsKey: "threshold_levels.p1",
  onLevels: (set) => told.push([...set]),
};
const paint = (state) => painted.push([...state.shownLevels]);
mod.buildLevels(s, levels, paint);
const buttons = [...s.levelButtons.values()];
"""


@needs_node
def test_build_levels_makes_one_button_per_level_in_a_group():
    shown = dom_run(
        MODULE,
        BAR
        + """
return {
  keys: [...s.levelButtons.keys()],
  role: s.toggles.getAttribute("role"),
  inGroup: buttons.every((b) => b.parentNode === s.toggles),
  tags: buttons.map((b) => b.tagName),
  ends: [s.few.className, s.many.className],
};
""",
    )

    assert shown["keys"] == ["likely", "uncertain"]
    assert shown["role"] == "group"
    assert shown["inGroup"] is True
    assert shown["tags"] == ["BUTTON", "BUTTON"]
    assert shown["ends"] == ["threshold-end", "threshold-end"]


@needs_node
def test_clicking_a_level_turns_it_off_keeps_it_per_project_and_tells_the_screen():
    shown = dom_run(
        MODULE,
        BAR
        + """
buttons[1].click();
return {
  shown: [...s.shownLevels], told, painted, kept: localStorage.getItem("cl.threshold_levels.p1"),
};
""",
    )

    assert shown["shown"] == ["likely"]
    assert shown["told"] == [["likely"]]
    assert shown["painted"] == [["likely"]]
    assert shown["kept"] == "likely"


@needs_node
def test_the_last_level_that_is_on_cannot_be_turned_off():
    shown = dom_run(
        MODULE,
        BAR
        + """
buttons[1].click();
buttons[0].click();
return { shown: [...s.shownLevels], told, kept: localStorage.getItem("cl.threshold_levels.p1") };
""",
    )

    assert shown["shown"] == ["likely"]
    assert shown["told"] == [["likely"]]
    assert shown["kept"] == "likely"


@needs_node
def test_turning_a_level_back_on_keeps_the_levels_in_their_fixed_order():
    shown = dom_run(
        MODULE,
        BAR
        + """
buttons[0].click();
buttons[0].click();
return { shown: [...s.shownLevels], told, kept: localStorage.getItem("cl.threshold_levels.p1") };
""",
    )

    assert shown["told"] == [["uncertain"], ["uncertain", "likely"]]
    assert shown["kept"] == "likely,uncertain"


@needs_node
def test_show_all_levels_turns_every_level_on_once_and_is_silent_when_all_are_on():
    shown = dom_run(
        MODULE,
        BAR
        + """
mod.showAllLevels(s, levels);
const silent = told.length;
s.shownLevels = new Set(["uncertain"]);
mod.showAllLevels(s, levels);
return { silent, shown: [...s.shownLevels], told, kept: localStorage.getItem("cl.threshold_levels.p1") };
""",
    )

    assert shown["silent"] == 0
    assert shown["shown"] == ["likely", "uncertain"]
    assert shown["told"] == [["likely", "uncertain"]]
    assert shown["kept"] == "likely,uncertain"


@needs_node
def test_paint_levels_writes_the_words_and_the_pressed_state_of_each_button():
    shown = dom_run(
        MODULE,
        BAR
        + """
s.shownLevels = new Set(["uncertain"]);
mod.paintLevels(s, { levels: "w.levels", few: "w.few", many: "w.many" });
return {
  group: s.toggles.getAttribute("aria-label"),
  pressed: buttons.map((b) => b.getAttribute("aria-pressed")),
  labels: buttons.map((b) => b.getAttribute("aria-label")),
  titles: buttons.map((b) => b.title),
  words: buttons.map((b) => b.lastChild.textContent),
  ends: [s.few.textContent, s.many.textContent],
};
""",
    )

    assert shown["group"] == "w.levels"
    assert shown["pressed"] == ["false", "true"]
    assert shown["labels"] == ["ui.learn.level.likely", "ui.learn.level.uncertain"]
    assert shown["titles"] == shown["labels"] == shown["words"]
    assert shown["ends"] == ["w.few", "w.many"]
