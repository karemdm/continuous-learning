"""The log of the application: one rotating file in the workspace and the console, with time, level and job.

``setup_logging`` is called once by ``serve``. Every record goes to ``<workspace>/logs/app.log`` (rotated at
``MAX_BYTES``, ``BACKUPS`` older files kept) as one line with the time, the level, the logger, the job being
run (``-`` outside a job) and the message; a traceback follows its line. The server's own lines (start,
access, unexpected failures) go the same way, because ``serve`` leaves the logging of uvicorn to this set-up.
The console is quieter: it shows the lines of the server's start and stop, the warnings and the errors, and
the rest only at the level ``debug``. The harmless traceback of a connection the browser closed first
(``ResetFilter``, Windows) is left out of both. The level comes from ``--log-level`` or
``CONTINUOUS_LEARNING_LOG_LEVEL``.
"""

import copy
import logging
import logging.handlers
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

LOG_FOLDER = "logs"
LOG_FILE = "app.log"
MAX_BYTES = 5 * 1024 * 1024
BACKUPS = 5
LEVELS: tuple[str, ...] = ("debug", "info", "warning", "error")
DEFAULT_LEVEL = "info"
LINE = "%(asctime)s %(levelname)s %(name)s [%(job)s] %(message)s"
NO_JOB = "-"
SERVER_LOGGER = "uvicorn.error"
ASYNCIO_LOGGER = "asyncio"
CLOSED_BY_BROWSER = "_call_connection_lost"

CURRENT_JOB: ContextVar[str] = ContextVar("current_job", default=NO_JOB)
# Line breaks and every other control character (C0, DEL, C1, line and paragraph separators).
CONTROL = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def escape_controls(text: str) -> str:
    """Write every control character of a text as an escape sequence, so it stays on one line.

    Args:
        text: the text.

    Returns:
        The text with no control character.
    """
    return CONTROL.sub(lambda match: match.group().encode("unicode_escape").decode("ascii"), text)


class SafeFormatter(logging.Formatter):
    """Format a record as one line: a line break or control character in a logged value is escaped.

    A value typed by the person or read from a file cannot end the line and forge another. The traceback that
    follows a line is written as it is.
    """

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802
        """Format the line of a record with its message and fields escaped.

        Args:
            record: the record.

        Returns:
            The line.
        """
        safe = copy.copy(record)
        for field in ("message", "name", "levelname", "job"):
            value = getattr(safe, field, None)
            if isinstance(value, str):
                setattr(safe, field, escape_controls(value))
        return super().formatMessage(safe)


class JobFilter(logging.Filter):
    """Put the id of the job the thread is running on every record (``-`` outside a job)."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Add ``job`` to a record.

        Args:
            record: the record.

        Returns:
            True: every record is kept.
        """
        record.job = CURRENT_JOB.get()
        return True


class ConsoleFilter(logging.Filter):
    """Keep the console readable: the server's start and stop lines, the warnings and the errors.

    The lines of each request and the information of the application stay in the log file.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Tell whether a record is shown in the console.

        Args:
            record: the record.

        Returns:
            True for a warning or worse, or a line of the server's start or stop.
        """
        return record.levelno >= logging.WARNING or record.name == SERVER_LOGGER


class ResetFilter(logging.Filter):
    """Drop the traceback asyncio writes on Windows when the browser closes a connection first.

    The browser drops connections all the time (a reload, a tab closed); the proactor event loop then says
    ``ConnectionResetError`` from ``_call_connection_lost``, which is harmless and buried the real errors.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Tell whether a record of the ``asyncio`` logger is kept.

        Args:
            record: the record.

        Returns:
            False for a connection reset while a closed connection is cleaned up, True for any other record.
        """
        error = record.exc_info[1] if record.exc_info else None
        return not (isinstance(error, ConnectionResetError) and CLOSED_BY_BROWSER in record.getMessage())


def quiet_resets() -> None:
    """Put one ``ResetFilter`` on the ``asyncio`` logger (calling it again adds no second one)."""
    asyncio_logger = logging.getLogger(ASYNCIO_LOGGER)
    if not any(isinstance(item, ResetFilter) for item in asyncio_logger.filters):
        asyncio_logger.addFilter(ResetFilter())


@contextmanager
def silent_logging() -> Iterator[None]:
    """Keep the log lines off the console while the block runs, for a command that runs the app inside itself.

    A process without a handler prints every warning through Python's last-resort handler, raw codes and paths
    of the errors included; a command prints only the translated message of its error.

    Yields:
        Nothing; the handler is removed when the block ends.
    """
    root = logging.getLogger()
    handler = logging.NullHandler()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)


def log_file(workspace: Path) -> Path:
    """Name the current log file of a workspace.

    Args:
        workspace: the root folder of the workspace.

    Returns:
        ``<workspace>/logs/app.log``.
    """
    return workspace / LOG_FOLDER / LOG_FILE


def setup_logging(workspace: Path, level: str = DEFAULT_LEVEL) -> Path:
    """Send the records of the application to the log file of the workspace and to the console.

    At a level other than ``debug`` the console shows only what ``ConsoleFilter`` keeps.

    Calling it again replaces the handlers it added before, so the records are never written twice.

    Args:
        workspace: the root folder of the workspace.
        level: one of ``LEVELS``.

    Returns:
        The log file.

    Raises:
        ValueError: if ``level`` is not one of ``LEVELS``.
        OSError: if the log folder cannot be created.
    """
    if level not in LEVELS:
        raise ValueError(level)
    path = log_file(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    formatter = SafeFormatter(LINE)
    handlers: list[logging.Handler] = [
        logging.handlers.RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8"),
        logging.StreamHandler(),
    ]
    root = logging.getLogger()
    for handler in [item for item in root.handlers if getattr(item, "continuous_learning", False)]:
        root.removeHandler(handler)
        handler.close()
    if level != "debug":
        handlers[1].addFilter(ConsoleFilter())
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.addFilter(JobFilter())
        handler.continuous_learning = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level.upper())
    quiet_resets()
    return path
