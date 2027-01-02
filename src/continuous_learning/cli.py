"""Command line: ``continuous-learning`` (also ``cl``)."""

import argparse
import importlib
import logging
import os
import sys
import threading
import time
import webbrowser
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from continuous_learning.cli_api import (
    archive_cmd,
    export_cmd,
    families_cmd,
    import_cmd,
    jobs_cmd,
    learn_cmd,
    notes_cmd,
    projects_cmd,
    runs_cmd,
    stop_cmd,
    trash_cmd,
    versions_cmd,
)
from continuous_learning.cli_api.runner import (
    DEVICE_HELP,
    HOME_HELP,
    PORT_DEFAULT,
    CommandParser,
    home_option,
    port_option,
)
from continuous_learning.cli_api.transport import build_app, health_of
from continuous_learning.cli_api.version_action import VersionAction
from continuous_learning.core.config import DEFAULT_HOST, ENV_CONTAINER, ENV_HOME, TRUE_TEXTS, load_settings
from continuous_learning.core.errors import AppError, message
from continuous_learning.core.errors_projects import (
    AppAlreadyRunning,
    AppOpenOnOtherPort,
    PortInUse,
    WorkspaceInUse,
)
from continuous_learning.core.logs import LEVELS, setup_logging, silent_logging
from continuous_learning.core.ports import port_in_use
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.core.bench_defaults import (
    DEFAULT_COMPONENT,
    DEFAULT_DEVICE,
    DEFAULT_FAMILY_N,
    DEFAULT_N,
)

if TYPE_CHECKING:
    import uvicorn

OPEN_WAIT = 60.0  # the most seconds to wait for the server to listen before giving up on opening the browser
OPEN_POLL = 0.1  # seconds between two looks at whether the server is listening
GRACEFUL_SECONDS = 10  # on stop, the most time the open connections of a browser hold the exit
MAX_BENCH_IMAGES = 100_000
ALL_INTERFACES = "0.0.0.0"  # only inside a container, whose port the host maps to its own loopback
BIND_HOSTS: tuple[str, ...] = (DEFAULT_HOST, ALL_INTERFACES)
OPEN_HOST_REFUSED = (
    f"--host {ALL_INTERFACES} is accepted only inside the Docker image ({ENV_CONTAINER}=1): the API has no"
    " authentication, so any computer of the network could use it"
)
OPEN_HOST_WARNING = (
    "Listening on all interfaces of the container: the API has no authentication, publish its port on"
    " 127.0.0.1 of the host only (as compose.yaml does)"
)
LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser of the command line.
    """
    parser = argparse.ArgumentParser(
        prog="continuous-learning",
        description="Teach a model with a few labeled images, then review its suggestions",
    )
    parser.add_argument("--version", action=VersionAction, nargs=0, help="show the version and exit")
    commands: argparse._SubParsersAction[argparse.ArgumentParser] = parser.add_subparsers(
        dest="command", metavar="command", parser_class=CommandParser
    )
    serve = commands.add_parser(
        "serve",
        help="run the local web server (127.0.0.1 by default)",
        description="Run the web app on the port until Ctrl+C or 'stop'. It holds the data folder: the other"
        " commands then ask it.",
    )
    serve.add_argument("--port", type=port_option, default=None, help=f"port to listen on ({PORT_DEFAULT})")
    serve.add_argument(
        "--host",
        type=host_option,
        choices=BIND_HOSTS,
        default=DEFAULT_HOST,
        help=(
            f"address to listen on (default: {DEFAULT_HOST}); {ALL_INTERFACES} is refused unless"
            f" {ENV_CONTAINER}=1, which only the Docker image sets"
        ),
    )
    serve.add_argument("--home", type=home_option, default=None, help=HOME_HELP)
    serve.add_argument("--open", dest="open_browser", action="store_true", help="open the browser when ready")
    serve.add_argument(
        "--log-level",
        choices=LEVELS,
        default=None,
        help="lowest level written to the log (default: info or CONTINUOUS_LEARNING_LOG_LEVEL)",
    )
    bench = commands.add_parser(
        "bench",
        help="measure how many images per second an image model reads",
        description="Measure how fast an image model reads images and keep the result in the data folder. It"
        " downloads no weights unless --download is given.",
    )
    bench.add_argument("--device", default=DEFAULT_DEVICE, help=DEVICE_HELP)
    bench.add_argument(
        "--n",
        type=count_argument,
        default=None,
        help=f"images (default: {DEFAULT_N}, {DEFAULT_FAMILY_N} for a family)",
    )
    bench.add_argument(
        "--component", default=DEFAULT_COMPONENT, help=f"dinov2-s, dinov2-b... (default: {DEFAULT_COMPONENT})"
    )
    bench.add_argument(
        "--family",
        default=None,
        help="a family to measure instead: det-matching-ntt, int-sam21, int-mobilesam...",
    )
    bench.add_argument("--images", type=Path, default=None, help="a folder of images (default: generated)")
    bench.add_argument(
        "--download", action="store_true", help="agree to download the weights when they are not cached"
    )
    bench.add_argument("--home", type=home_option, default=None, help=HOME_HELP)
    stop_cmd.add_parser(commands)
    projects_cmd.add_parser(commands)
    import_cmd.add_parser(commands)
    learn_cmd.add_parser(commands)
    families_cmd.add_parser(commands)
    versions_cmd.add_parser(commands)
    runs_cmd.add_parser(commands)
    export_cmd.add_parser(commands)
    notes_cmd.add_parser(commands)
    jobs_cmd.add_parser(commands)
    trash_cmd.add_parser(commands)
    archive_cmd.add_parser(commands)
    return parser


def host_option(value: str) -> str:
    """Validate ``--host``: the all-interfaces address only inside the Docker image.

    Args:
        value: the address.

    Returns:
        The address, unchanged.

    Raises:
        argparse.ArgumentTypeError: if it is the all-interfaces address and the server is not in a container.
    """
    if value == ALL_INTERFACES and not in_container():
        raise argparse.ArgumentTypeError(OPEN_HOST_REFUSED)
    return value


def count_argument(value: str) -> int:
    """Validate the ``--n`` option.

    Args:
        value: the text of the number.

    Returns:
        The number.

    Raises:
        argparse.ArgumentTypeError: if it is not a whole number from 1 to 100000.
    """
    if not value.isdigit() or not 1 <= int(value) <= MAX_BENCH_IMAGES:
        raise argparse.ArgumentTypeError(f"a whole number from 1 to {MAX_BENCH_IMAGES}")
    return int(value)


def announce_when_listening(server: "uvicorn.Server", url: str, language: str, open_browser: bool) -> bool:
    """Say that the app is ready once the server is listening, and open the browser if asked.

    The browser is only opened then, so the page never meets a refused connection.

    Args:
        server: the uvicorn server; its ``started`` flag turns on after it bound the port and the app started.
        url: the address of the app.
        language: ``pt`` or ``en``, the language of the line printed.
        open_browser: whether to open the browser at ``url``.

    Returns:
        True if the line was printed; False if the server was asked to exit or did not start within
        ``OPEN_WAIT`` seconds (nothing is printed or opened then).
    """
    deadline = time.monotonic() + OPEN_WAIT
    while not server.started:
        if server.should_exit or time.monotonic() >= deadline:
            return False
        time.sleep(OPEN_POLL)
    print(message("serve_ready", {"url": url}, language), flush=True)
    if open_browser:
        webbrowser.open(url)
    return True


def serve(
    port: int | None, open_browser: bool, log_level: str | None = None, bind: str = DEFAULT_HOST
) -> int:
    """Run the web server until it is stopped.

    The log goes to ``<workspace>/logs/app.log`` and to the console (``core/logs.py``); uvicorn writes its
    lines through it. Whatever address it listens on, the guard of ``web/guard.py`` still accepts only the
    ``Host`` names ``127.0.0.1`` and ``localhost``: inside a container, the host maps its loopback port to it.

    Args:
        port: the port to listen on; None uses ``CONTINUOUS_LEARNING_PORT`` or the default.
        open_browser: whether to open the browser once the server is listening (a line says so either way).
        log_level: the lowest level logged; None uses ``CONTINUOUS_LEARNING_LOG_LEVEL`` or ``info``.
        bind: the address to listen on, the loopback address unless the server runs in a container.

    Returns:
        The exit code: 0 after a normal stop (also Ctrl+C), 1 if the settings are invalid, the port is taken
        or the workspace is in use, also when a command takes it as the server starts (nothing is created
        then).
    """
    try:
        settings = load_settings()
    except AppError as error:
        print(error.translate(), file=sys.stderr)
        return 1
    if port is not None:
        settings = replace(settings, port=port)
    if log_level is not None:
        settings = replace(settings, log_level=log_level)
    if port_in_use(bind, settings.port):  # before the workspace: a refused start creates nothing
        taken: AppError = PortInUse(settings.port)
        if health_of(settings) is not None:  # not another program: this app, already open there
            taken = AppAlreadyRunning(settings.port, f"http://{settings.host}:{settings.port}")
        print(taken.translate(settings.language), file=sys.stderr)
        return 1
    try:
        Workspace.open(settings.workspace).close()  # fail early with a friendly text if it is in use
    except WorkspaceInUse as error:
        served = error.params["port"]  # a server of this data folder on another port: say where it answers
        held = error if served is None else AppOpenOnOtherPort(served, f"http://{settings.host}:{served}")
        print(held.translate(settings.language), file=sys.stderr)
        return 1
    except AppError as error:
        print(error.translate(settings.language), file=sys.stderr)
        return 1
    url = f"http://{settings.host}:{settings.port}"
    # the modules of the app take a while to read: say at once that it is starting
    print(message("serve_starting", {"url": url}, settings.language), flush=True)
    setup_logging(settings.workspace, settings.log_level)
    if bind == ALL_INTERFACES:
        LOGGER.warning(OPEN_HOST_WARNING)
    uvicorn = importlib.import_module("uvicorn")  # only a server needs it: other commands start without it
    app = build_app(settings, warm=True)
    config = uvicorn.Config(
        app,
        host=bind,
        port=settings.port,
        log_level=settings.log_level,
        log_config=None,
        timeout_graceful_shutdown=GRACEFUL_SECONDS,
    )
    server = uvicorn.Server(config)
    app.state.server = server  # the stop route asks it to exit (web/api/system/server_api.py)
    threading.Thread(
        target=announce_when_listening, args=(server, url, settings.language, open_browser), daemon=True
    ).start()
    try:
        server.run()
    except KeyboardInterrupt:  # uvicorn raises the interrupt again after a complete shutdown: a normal stop
        LOGGER.info("Stopped by the user (Ctrl+C)")
    refusal = getattr(app.state, "refusal", None)  # a command took the data folder after the check above
    if refusal is not None:
        print(refusal.translate(settings.language), file=sys.stderr)
        return 1
    return 0


def interactive_line(result: JsonObject) -> str:
    """Write the result of the click-to-segment bench in one line.

    Args:
        result: what ``run_interactive_bench`` returned.

    Returns:
        The line: encoder seconds per image, decoder milliseconds per click, clicks to IoU 0.9 when measured.
    """
    encode = result["encode_seconds"]
    decode = result["decode_seconds"]
    line = (
        f"encoder {'-' if encode is None else f'{encode:.2f}'} s/image ({result['encoded']} images,"
        f" {result['source']}), decoder {'-' if decode is None else f'{decode * 1000:.0f}'} ms/click"
    )
    if result["clicks_to_90"] is not None:
        line += f", {result['clicks_to_90']} clicks to IoU 0.9 ({result['reached_90']} reached)"
    return f"{line}, peak RAM {result['peak_ram_mb']} MB"


def bench(args: argparse.Namespace) -> int:
    """Measure a backbone and record the result in the workspace.

    Args:
        args: the parsed options (``device``, ``n``, ``component``, ``family``, ``images``, ``download``).

    Returns:
        The exit code: 0 after a measure, 1 when it could not run (the reason is printed).
    """
    # the benchmarks load numpy and the ML code: only the command that measures reads them
    bench_module = importlib.import_module("continuous_learning.ml.core.bench")
    interactive = importlib.import_module("continuous_learning.ml.core.bench_interactive")
    components_module = importlib.import_module("continuous_learning.ml.catalog.components")
    families_module = importlib.import_module("continuous_learning.ml.catalog.families")
    devices_module = importlib.import_module("continuous_learning.ml.envs.devices")
    try:
        settings = load_settings()
        components = components_module.Components()
        with Workspace.open(settings.workspace) as workspace:
            devices = devices_module.DeviceProbe(settings.ml_python_path(), components.requires())
            if args.family in interactive.INTERACTIVE_FAMILIES:
                result = interactive.run_interactive_bench(
                    workspace.root,
                    components,
                    devices,
                    args.device,
                    args.n or DEFAULT_FAMILY_N,
                    args.images,
                    args.download,
                    family=args.family,
                )
            elif args.family:
                families = families_module.Families()
                devices = devices_module.DeviceProbe(
                    settings.ml_python_path(), [*families.requires(), *components.requires()]
                )
                result = bench_module.run_family_bench(
                    workspace.root,
                    families,
                    components,
                    devices,
                    args.family,
                    args.device,
                    args.n or DEFAULT_FAMILY_N,
                    args.images,
                    args.download,
                )
            else:
                result = bench_module.run_bench(
                    workspace.root,
                    components,
                    devices,
                    args.component,
                    args.device,
                    args.n or DEFAULT_N,
                    args.images,
                    args.download,
                )
    except AppError as error:
        print(error.translate(), file=sys.stderr)
        return 1
    if args.family in interactive.INTERACTIVE_FAMILIES:
        print(interactive_line(result))
        return 0
    if args.family:
        print(
            f"{result['images_per_second']:.2f} images/s ({result['predicted']} images, {result['source']}), "
            f"peak RAM {result['peak_ram_mb']} MB"
        )
        return 0
    print(
        f"{result['images_per_second']:.2f} images/s ({result['embedded']} images, {result['source']}, "
        f"batch {result['batch_size']}, {result['size']} px), load {result['load_seconds']:.1f} s, "
        f"peak RAM {result['peak_ram_mb']} MB"
    )
    return 0


def apply_home(args: argparse.Namespace) -> None:
    """Make ``--home`` the data folder of this run, as ``CONTINUOUS_LEARNING_HOME`` would.

    The variable is set in this process, so the settings and the workers it starts read the same folder.

    Args:
        args: the parsed options; a command without ``--home``, or with none given, changes nothing.
    """
    home = getattr(args, "home", None)
    if home is not None:
        os.environ[ENV_HOME] = str(home)


def utf8_output() -> None:
    """Write stdout and stderr in UTF-8, so the quotes and accents of the texts survive a pipe on Windows.

    A console or a pipe on Windows defaults to the code page of the system, which cannot write “ or ã: piped
    output then showed ``?``. A stream that cannot be reconfigured (a test capture) is left as it is.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def in_container() -> bool:
    """Tell whether the server runs inside the Docker image, the only place it may listen on all interfaces.

    Returns:
        True when ``CONTINUOUS_LEARNING_CONTAINER`` is set to a true value (``1``, ``true``, ``yes``, ``on``).
    """
    return os.environ.get(ENV_CONTAINER, "").strip().lower() in TRUE_TEXTS


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: the arguments after the program name; None reads ``sys.argv``.

    Returns:
        The exit code, 0 on success.
    """
    utf8_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    apply_home(args)
    if args.command == "serve":
        with silent_logging():  # a refused start prints its message, never the raw log line of the error
            return serve(args.port, args.open_browser, args.log_level, args.host)
    if args.command == "bench":
        with silent_logging():
            return bench(args)
    if args.command == "stop":
        return stop_cmd.run(args)
    if args.command == "projects":
        return projects_cmd.run(args)
    if args.command == "import":
        return import_cmd.run(args)
    if args.command == "export":
        return export_cmd.run(args)
    if args.command in ("versions", "suggest"):
        return versions_cmd.run(args)
    if args.command == "runs":
        return runs_cmd.run(args)
    if args.command == "notes":
        return notes_cmd.run(args)
    if args.command == "jobs":
        return jobs_cmd.run(args)
    if args.command == "trash":
        return trash_cmd.run(args)
    if args.command == "archive":
        return archive_cmd.run(args)
    if args.command == "families":
        return families_cmd.run(args)
    if args.command in ("learn", "measure"):
        return learn_cmd.run(args)
    parser.print_help()
    return 0
