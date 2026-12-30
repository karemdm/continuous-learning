"""Command ``stop``: ask the app on a port to exit cleanly, as Ctrl+C in its terminal would.

It asks the server through ``/api/health`` and ``POST /api/server/stop``, whose answer names the process of
the server: the command waits for that process to end, so its log files and the data folder are free when it
says so. A process the server had started (a worker) that outlives it is ended then. A server still running
after ``WAIT_SECONDS`` is ended with the processes it started, and the command says so. A server that names no
process is awaited until the port stops answering. A server that works on another data folder is left running
(``server_other_workspace``), as the other commands refuse it; nothing answering on the port is
``server_on_other_port`` when the lock of the data folder names the port its server answers on, else
``server_not_running``. Exit code 0 once the server is gone, 1 otherwise.
"""

import argparse
import sys
import time
from dataclasses import replace

import psutil

from continuous_learning.cli_api.runner import FAILED, HOME_HELP, OK, PORT_DEFAULT, home_option, port_option
from continuous_learning.cli_api.transport import POLL_SECONDS, ApiError, HttpTransport, health_of
from continuous_learning.core.config import Settings, load_settings
from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import (
    ServerLost,
    ServerNotRunning,
    ServerOnOtherPort,
    ServerOtherWorkspace,
)
from continuous_learning.core.process_tree import kill_tree
from continuous_learning.core.workspace import served_port, workspace_key

STOP_PATH = "/api/server/stop"
# time for the server to end by itself: the open connections of a browser (10 s), then its warm workers of
# click-to-segment and the lanes of the job queue together (``CLOSE_SECONDS``, 30 s); after it the server
# and its processes are ended
WAIT_SECONDS = 60.0
END_SECONDS = 10.0  # time for the processes to go once they are ended
STOPPED = {"en": "The app on port {port} stopped.", "pt": "O app na porta {port} foi encerrado."}
STILL_RUNNING = {
    "en": "The app on port {port} was asked to stop but still answers. Wait a moment and run stop again.",
    "pt": "O app na porta {port} recebeu o pedido para encerrar, mas ainda responde. Aguarde um pouco e"
    " rode stop de novo.",
}
ENDED = {
    "en": "The app on port {port} did not stop in time, so its process {pid} and the processes it started"
    " were ended. Jobs that were running start again with the next serve.",
    "pt": "O app na porta {port} não encerrou a tempo, então o processo {pid} e os processos que ele iniciou"
    " foram finalizados. Jobs que estavam rodando voltam a rodar no próximo serve.",
}
STILL_ALIVE = {
    "en": "The app on port {port} was asked to stop but its process {pid} still runs and could not be ended."
    " End process {pid} in the Task Manager (or with kill {pid}), then run serve again.",
    "pt": "O app na porta {port} recebeu o pedido para encerrar, mas o processo {pid} ainda está rodando e"
    " não pôde ser finalizado. Finalize o processo {pid} no Gerenciador de Tarefas (ou com kill {pid}) e"
    " rode serve de novo.",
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
    stop = commands.add_parser(
        "stop",
        help="stop the app running on a port (the one serve started)",
        description="Ask the app on the port to exit cleanly, as Ctrl+C in its terminal would, and wait until"
        " it is gone.",
    )
    stop.add_argument("--port", type=port_option, default=None, help=f"port of the app ({PORT_DEFAULT})")
    stop.add_argument("--home", type=home_option, default=None, help=HOME_HELP)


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


def end_family(family: list[psutil.Process], seconds: float = END_SECONDS) -> bool:
    """End the server and every process it started that is still running.

    Args:
        family: the server first, then the processes it started (``family_of``).
        seconds: how long to wait for them to go after they are ended.

    Returns:
        True once all of them are gone, False if one still runs.
    """
    for process in family:
        if process.is_running():
            kill_tree(process.pid)
    _, alive = psutil.wait_procs(family, timeout=seconds)
    return not alive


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
    """Ask the app on the port to stop and wait for it and its process to go; end them if they stay.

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
        elsewhere = served_port(
            settings.workspace
        )  # the server of this data folder may answer on another port
        refusal: AppError = ServerNotRunning(settings.port)
        if elsewhere is not None and elsewhere != settings.port:
            refusal = ServerOnOtherPort(settings.port, elsewhere)
        print(refusal.translate(settings.language), file=sys.stderr)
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
    except ServerLost as error:
        print(error.translate(settings.language), file=sys.stderr)
        return FAILED
    if not (isinstance(answer, dict) and answer.get("stopping")):
        return say(CANNOT_STOP, settings, failed=True)
    pid = answer.get("pid")
    family = family_of(pid) if isinstance(pid, int) else []
    if family and not wait_until_gone(family):  # a gone process no longer answers on the port either
        if not end_family(family):
            return say(STILL_ALIVE, settings, failed=True, pid=pid)
        return say(ENDED, settings, failed=False, pid=pid)
    if not family and not wait_until_down(settings):
        return say(STILL_RUNNING, settings, failed=True)
    return say(STOPPED, settings, failed=False)
