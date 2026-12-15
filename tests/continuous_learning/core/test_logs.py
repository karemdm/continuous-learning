import logging
import threading

import pytest

from continuous_learning.core import logs


@pytest.fixture
def root_logger():
    """Give the root logger back as it was: the handlers ``setup_logging`` adds are closed and removed."""
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield root
    for handler in [item for item in root.handlers if item not in handlers]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)


def in_a_job() -> None:
    """Log a line from a thread that runs a job."""
    logs.CURRENT_JOB.set("j0042")
    logging.getLogger("continuous_learning.test").warning("job line")


def test_log_file_is_in_the_logs_folder_of_the_workspace(tmp_path):
    assert logs.log_file(tmp_path) == tmp_path / "logs" / "app.log"


def test_records_go_to_the_file_with_time_level_logger_and_job(tmp_path, root_logger):
    path = logs.setup_logging(tmp_path, "info")
    logging.getLogger("continuous_learning.test").info("plain line")
    thread = threading.Thread(target=in_a_job)
    thread.start()
    thread.join()
    for handler in root_logger.handlers:
        handler.flush()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].endswith(" INFO continuous_learning.test [-] plain line")
    assert lines[1].endswith(" WARNING continuous_learning.test [j0042] job line")
    assert lines[0][:4].isdigit()  # the line starts with the date


def test_level_drops_the_lower_records(tmp_path, root_logger):
    path = logs.setup_logging(tmp_path, "warning")
    logging.getLogger("continuous_learning.test").info("dropped")
    logging.getLogger("continuous_learning.test").error("kept")
    for handler in root_logger.handlers:
        handler.flush()
    assert path.read_text(encoding="utf-8").count("\n") == 1


def test_a_second_setup_replaces_its_own_handlers(tmp_path, root_logger):
    before = len(root_logger.handlers)
    logs.setup_logging(tmp_path, "info")
    logs.setup_logging(tmp_path, "debug")
    assert len(root_logger.handlers) == before + 2
    assert root_logger.level == logging.DEBUG


def test_an_unknown_level_is_refused(tmp_path, root_logger):
    with pytest.raises(ValueError):
        logs.setup_logging(tmp_path, "loud")
    assert not (tmp_path / "logs").exists()
