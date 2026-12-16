from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts


def test_the_selection_bar_makes_a_new_task_of_the_selected_images():
    move = read_static("js", "components", "data", "data-task-move.js")
    assert 's.q("#selection-bar").insertBefore(button, s.q("#selection-remove"))' in move
    assert "/tasks/from-images?type=" in move and "body: { image_ids: ids, name, job_size }" in move
    assert "createTaskFields(" in move and "fields.showError(error, errorText(error))" in move
    assert "s.taskPanel.reload();" in move and "s.grid.reload(s.filter);" in move
    assert "buildTaskMove(s);" in read_static("js", "components", "data-library.js")
    assert texts("pt")["ui.data.task_move.button"] == "Mover para task"
    assert texts("en")["ui.data.task_move.title.other"] == "Move {count} images to a new task"
