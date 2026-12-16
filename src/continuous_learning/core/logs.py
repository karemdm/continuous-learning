"""The log of the application: one rotating file in the workspace and the console, with time, level and job.

``setup_logging`` is called once by ``serve``. Every record goes to ``<workspace>/logs/app.log`` (rotated at
``MAX_BYTES``, ``BACKUPS`` older files kept) as one line with the time, the level, the logger, the job being
run (``-`` outside a job) and the message; a traceback follows its line. The server's own lines (start,
access, unexpected failures) go the same way, because ``serve`` leaves the logging of uvicorn to this set-up.
The console is quieter: it shows the lines of the server's start and stop, the warnings and the errors, and
the rest only at the level ``debug``. The level comes from ``--log-level`` or
``CONTINUOUS_LEARNING_LOG_LEVEL``.
"""

import logging
import logging.handlers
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

CURRENT_JOB: ContextVar[str] = ContextVar("current_job", default=NO_JOB)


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
    formatter = logging.Formatter(LINE)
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
    return path
