from tests.continuous_learning.web.page_helpers import read_label_screen, read_static


def test_a_read_that_began_before_a_write_does_not_undo_the_label_of_the_last_image():
    """Keys pressed fast: a stale read of the next image showed it as unlabeled (#883)."""
    session = read_static("js", "components", "label-session.js")
    assert "changes += 1;" in session
    assert "if (at === changes) {" in session and "    changes: () => changes," in session
    screen = read_label_screen()
    assert "const wrote = s.session.changes();" in screen and "s.session.changes() !== wrote" in screen
