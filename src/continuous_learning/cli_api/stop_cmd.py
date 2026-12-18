"""Command ``stop``: ask the app on a port to exit cleanly, as Ctrl+C in its terminal would.

It asks the server through ``/api/health`` and ``POST /api/server/stop``, whose answer names the process of
the server: the command waits for that process to end, so its log files and the data folder are free when it
says so. A process the server had started (a worker) that outlives it is ended then. A server that names no
process is awaited until the port stops answering. A server that works on another data folder is left running
(``server_other_workspace``), as the other commands refuse it; nothing answering on the port is
``server_not_running``. Exit code 0 once the server is gone, 1 otherwise.
"""

import argparse
import sys
import time
from dataclasses import replace

import psutil

from continuous_learning.cli_api.runner import FAILED, OK, home_option, port_option
from continuous_learning.cli_api.transport import ApiError, HttpTransport, health_of
from continuous_learning.core.config import Settings, load_settings
from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import ServerNotRunning, ServerOtherWorkspace
from continuous_learning.core.workspace import workspace_key
from continuous_learning.ml.core.runner import kill_tree

STOP_PATH = "/api/server/stop"
WAIT_SECONDS = 30.0  # time for a running job to go back to the queue and the workspace to be released
POLL_SECONDS = 0.5
STOPPED = {"en": "The app on port {port} stopped.", "pt": "O app na porta {port} foi encerrado."}
STILL_RUNNING = {
    "en": "The app on port {port} was asked to stop but still answers. Wait a moment and run stop again.",
    "pt": "O app na porta {port} recebeu o pedido para encerrar, mas ainda responde. Aguarde um pouco e"
    " rode stop de novo.",
}
STILL_ALIVE = {
    "en": "The app on port {port} was asked to stop but its process {pid} still runs. Wait a moment and run"
    " stop again.",
    "pt": "O app na porta {port} recebeu o pedido para encerrar, mas o processo {pid} ainda está rodando."
    " Aguarde um pouco e rode stop de novo.",
}
CANNOT_STOP = {
    "en": "The app on port {port} was not started by serve, so it cannot be stopped from here.",
    "pt": "O app na porta {port} não foi iniciado por serve, então não pode ser encerrado daqui.",
}


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the ``stop`` command.

    Args:
        commands: the sub-commands of the main parser.
    """
    stop = commands.add_parser("stop", help="stop the app running on a port (the one serve started)")
    stop.add_argument(
        "--port", type=port_option, default=None, help="port of the app (default: 8095 or the settings)"
    )
    stop.add_argument("--home", type=home_option, default=None, help="data folder of the app (see serve)")


def wait_until_down(settings: Settings, seconds: float = WAIT_SECONDS) -> bool:
    """Wait for the port to stop answering.

    Args:
        settings: the host and the port.
        seconds: how long to wait at most.

    Returns:
        True once nothing answers ``ok`` on the port, False if it still does after ``seconds``.
    """
    deadline = time.monotonic() + seconds
    while health_of(settings) is not None:
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_SECONDS)
    return True


def family_of(pid: int) -> list[psutil.Process]:
    """Find the process of the server and the processes it started.

    Args:
        pid: the process id the server gave.

    Returns:
        The server first, then its descendants; empty when the process is already gone.
    """
    try:
        server = psutil.Process(pid)
        return [server, *server.children(recursive=True)]
    except psutil.Error:
        return []


def wait_until_gone(family: list[psutil.Process], seconds: float = WAIT_SECONDS) -> bool:
    """Wait for the server process to end, then end the processes it started that are left.

    Args:
        family: the server first, then the processes it started (``family_of``).
        seconds: how long to wait for the server at most.

    Returns:
        True once the server process is gone, False if it still runs after ``seconds``.
    """
    if not family:
        return True
    _, alive = psutil.wait_procs(family[:1], timeout=seconds)
    if alive:
        return False
    for process in family[1:]:
        if process.is_running():
            kill_tree(process.pid)
    return True


def say(texts: dict[str, str], settings: Settings, failed: bool, pid: int | None = None) -> int:
    """Print a line of the command in the language of the settings.

    Args:
        texts: the line per language, with ``{port}`` (and ``{pid}``).
        settings: the language and the port.
        failed: whether the line goes to stderr as a failure.
        pid: the process of the server, for a line that names it.

    Returns:
        ``FAILED`` when ``failed``, else ``OK``.
    """
    line = texts.get(settings.language, texts["en"]).format(port=settings.port, pid=pid)
    print(line, file=sys.stderr if failed else sys.stdout)
    return FAILED if failed else OK


def run(args: argparse.Namespace) -> int:
    """Ask the app on the port to stop and wait for it and its process to go.

    Args:
        args: the parsed options (``port``; ``home`` was applied by ``main``).

    Returns:
        The exit code.
    """
    try:
        settings = load_settings()
    except AppError as error:
        print(error.translate(), file=sys.stderr)
        return FAILED
    if args.port is not None:
        settings = replace(settings, port=args.port)
    health = health_of(settings)
    if health is None:
        print(ServerNotRunning(settings.port).translate(settings.language), file=sys.stderr)
        return FAILED
    served = health.get("workspace")
    if served is not None and served != workspace_key(settings.workspace):
        print(ServerOtherWorkspace(settings.port).translate(settings.language), file=sys.stderr)
        return FAILED
    try:
        answer = HttpTransport(settings).call("POST", STOP_PATH)
    except ApiError as error:
        print(error.detail, file=sys.stderr)
        return FAILED
    if not (isinstance(answer, dict) and answer.get("stopping")):
        return say(CANNOT_STOP, settings, failed=True)
    pid = answer.get("pid")
    family = family_of(pid) if isinstance(pid, int) else []
    if family and not wait_until_gone(family):  # a gone process no longer answers on the port either
        return say(STILL_ALIVE, settings, failed=True, pid=pid)
    if not family and not wait_until_down(settings):
        return say(STILL_RUNNING, settings, failed=True)
    return say(STOPPED, settings, failed=False)
