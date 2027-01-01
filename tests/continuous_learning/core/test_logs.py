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


def console_of(root):
    """Give the console handler ``setup_logging`` added."""
    return next(
        item
        for item in root.handlers
        if getattr(item, "continuous_learning", False) and not isinstance(item, logging.FileHandler)
    )


def record(name, level):
    """Build a record of a logger at a level."""
    return logging.LogRecord(name, level, __file__, 1, "line", None, None)


def test_the_console_shows_the_start_warnings_and_errors_only(tmp_path, root_logger):
    logs.setup_logging(tmp_path, "info")
    console = console_of(root_logger)
    assert not console.filter(record("uvicorn.access", logging.INFO))
    assert not console.filter(record("continuous_learning.test", logging.INFO))
    assert console.filter(record("uvicorn.error", logging.INFO))
    assert console.filter(record("continuous_learning.test", logging.WARNING))
    assert console.filter(record("uvicorn.access", logging.ERROR))


def test_the_access_lines_still_go_to_the_file(tmp_path, root_logger, monkeypatch):
    access = logging.getLogger("uvicorn.access")
    # another test may have run uvicorn, which sets this logger up on its own
    monkeypatch.setattr(access, "propagate", True)
    monkeypatch.setattr(access, "disabled", False)
    monkeypatch.setattr(access, "level", logging.NOTSET)
    parent = logging.getLogger("uvicorn")  # uvicorn's own config stops its records at this logger
    monkeypatch.setattr(parent, "propagate", True)
    monkeypatch.setattr(parent, "disabled", False)
    logging.disable(logging.NOTSET)
    path = logs.setup_logging(tmp_path, "info")
    access.info("GET /api/jobs 200")
    for handler in root_logger.handlers:
        handler.flush()
    assert "GET /api/jobs 200" in path.read_text(encoding="utf-8")


def test_at_debug_the_console_shows_every_line(tmp_path, root_logger):
    logs.setup_logging(tmp_path, "debug")
    assert console_of(root_logger).filter(record("uvicorn.access", logging.INFO))


def asyncio_record(
    error, message="Exception in callback _ProactorBasePipeTransport._call_connection_lost(None)"
):
    """Build the record asyncio writes when a callback fails with an error."""
    return logging.LogRecord("asyncio", logging.ERROR, __file__, 1, message, None, (type(error), error, None))


def test_a_connection_the_browser_closed_leaves_no_traceback(tmp_path, root_logger):
    logs.setup_logging(tmp_path, "info")
    logs.setup_logging(tmp_path, "info")
    asyncio_logger = logging.getLogger("asyncio")
    resets = [item for item in asyncio_logger.filters if isinstance(item, logs.ResetFilter)]
    assert len(resets) == 1
    assert not asyncio_logger.filter(asyncio_record(ConnectionResetError(10054, "reset")))
    assert asyncio_logger.filter(asyncio_record(ValueError("real")))
    assert asyncio_logger.filter(
        asyncio_record(ConnectionResetError(10054, "reset"), "Exception in callback other()")
    )
    asyncio_logger.removeFilter(resets[0])


def test_silent_logging_keeps_a_process_without_handlers_off_the_console(root_logger, capsys):
    root_logger.handlers.clear()
    with logs.silent_logging():
        logging.getLogger("x").warning("export_folder_not_empty: path=/secret")
    assert capsys.readouterr().err == ""
    assert root_logger.handlers == []  # the handler is gone after the block


def test_a_line_break_in_a_logged_value_cannot_forge_a_line(tmp_path, root_logger):
    path = logs.setup_logging(tmp_path, "info")
    forged = "C:\\nope\n2027-01-01 09:59:59,999 ERROR uvicorn.access [-] FORGED\r\x1b[31m\u2028x"
    logging.getLogger("continuous_learning.test").warning("export_parent_not_found: path=%s", forged)
    for handler in root_logger.handlers:
        handler.flush()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "\\n2027-01-01 09:59:59,999 ERROR uvicorn.access [-] FORGED\\r\\x1b[31m\\u2028x" in lines[0]
    assert "\x1b" not in lines[0]


def test_a_traceback_keeps_its_lines(tmp_path, root_logger):
    path = logs.setup_logging(tmp_path, "info")
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("continuous_learning.test").exception("failed")
    for handler in root_logger.handlers:
        handler.flush()
    assert "Traceback" in path.read_text(encoding="utf-8").splitlines()[1]
