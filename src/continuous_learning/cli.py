"""Command line: ``continuous-learning`` (also ``cl``)."""

import argparse
import sys
import threading
import webbrowser
from collections.abc import Sequence
from dataclasses import replace

import uvicorn

from continuous_learning import __version__
from continuous_learning.config import load_settings, parse_port
from continuous_learning.errors import AppError
from continuous_learning.web.app import create_app
from continuous_learning.workspace import Workspace

OPEN_DELAY = 1.0  # seconds to let the server start before the browser is opened


def port_argument(value: str) -> int:
    """Validate the ``--port`` option.

    Args:
        value: the text of the port.

    Returns:
        The port as a number.

    Raises:
        argparse.ArgumentTypeError: if it is not a whole number from 1024 to 65535.
    """
    try:
        return parse_port(value)
    except AppError as error:
        raise argparse.ArgumentTypeError(error.translate()) from error


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser of the command line.
    """
    parser = argparse.ArgumentParser(
        prog="continuous-learning",
        description="Few-shot and continual learning on abstract objects",
    )
    parser.add_argument("--version", action="version", version=f"continuous-learning {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command")
    serve = commands.add_parser("serve", help="run the local web server (127.0.0.1 only)")
    serve.add_argument(
        "--port", type=port_argument, default=None, help="port to listen on (default: 8095 or the settings)"
    )
    serve.add_argument("--open", dest="open_browser", action="store_true", help="open the browser when ready")
    return parser


def serve(port: int | None, open_browser: bool) -> int:
    """Run the web server on the loopback address until it is stopped.

    Args:
        port: the port to listen on; None uses ``CONTINUOUS_LEARNING_PORT`` or the default.
        open_browser: whether to open the browser once the server had a moment to start.

    Returns:
        The exit code: 0 after a normal stop, 1 if the settings are invalid or the workspace is in use.
    """
    try:
        settings = load_settings()
    except AppError as error:
        print(error.translate(), file=sys.stderr)
        return 1
    if port is not None:
        settings = replace(settings, port=port)
    try:
        Workspace.open(settings.workspace).close()  # fail early with a friendly text if it is in use
    except AppError as error:
        print(error.translate(settings.language), file=sys.stderr)
        return 1
    url = f"http://{settings.host}:{settings.port}"
    if open_browser:
        opener = threading.Timer(OPEN_DELAY, webbrowser.open, args=(url,))
        opener.daemon = True
        opener.start()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: the arguments after the program name; None reads ``sys.argv``.

    Returns:
        The exit code, 0 on success.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return serve(args.port, args.open_browser)
    parser.print_help()
    return 0
