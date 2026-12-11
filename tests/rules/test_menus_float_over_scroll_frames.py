"""A menu in any scrolling table frame floats over the page, so a short table never cuts it (issue #1171)."""

from pathlib import Path

STATIC = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web" / "static"


def test_the_menu_floats_when_it_sits_in_a_table_frame_like_the_tasks_table():
    menu = (STATIC / "js" / "components" / "menu.js").read_text(encoding="utf-8")
    tasks = (STATIC / "js" / "components" / "task-list.js").read_text(encoding="utf-8")
    assert 'class: "table-frame tasks-frame"' in tasks
    assert '.closest(".table-frame, .table-scroll")' in menu
