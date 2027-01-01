"""Shared part of the API commands: the options, the connection, the output and the exit code.

Exit codes: 0 when it worked (a job ends ``done``); 1 when a job failed or was cancelled, or when the API or
the settings refused (the text goes to stderr; with ``--json`` stderr holds ``{"error": {"code", "detail",
"params"}}`` too); 2 for a wrong option (argparse).
"""

import argparse
import json
import socket
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

from continuous_learning.cli_api.jobs import job_failed
from continuous_learning.cli_api.transport import (
    ApiError,
    InProcessTransport,
    Transport,
    connect,
    wait_for_server,
)
from continuous_learning.core.config import (
    DEFAULT_PORT,
    ENV_HOME,
    ENV_PORT,
    load_settings,
    parse_port,
    parse_workspace,
)
from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import (
    ServerNotListening,
    ServerOnOtherHost,
    ServerOnOtherPort,
    TypeChoiceNeeded,
    TypeNotInProject,
    WorkspaceInUse,
)

OK = 0
FAILED = 1
DEFAULT_TYPE = "classification"  # the type kept when a project has several and --type is not given
TYPE_HELP = (  # the one rule of every command with --type
    f"annotation type (default: the only one of the project; with several, {DEFAULT_TYPE} if it has it,"
    " else name one)"
)
DEVICE_HELP = "auto, cpu, mps or cuda:N (default: auto)"
PORT_DEFAULT = f"default: {DEFAULT_PORT} or {ENV_PORT}"  # the --port of every command
HOME_HELP = f"data folder (default: ~/.continuous-learning or {ENV_HOME})"  # the --home of every command
# the next step in the terminal for a refusal the app answers with a dialog
NEXT_STEP = {
    "weights_consent_required": {
        "en": "Run again with --download to download them.",
        "pt": "Rode de novo com --download para baixá-los.",
    },
    "nothing_new": {
        "en": "In the terminal: versions --current {model} makes m{model} current (if it is not yet), then"
        " suggest writes suggestions for the images added since.",
        "pt": "No terminal: versions --current {model} torna a m{model} atual (se ainda não for), e depois"
        " suggest escreve sugestões para as imagens adicionadas depois.",
    },
}
# the text of an error said in terminal words, in place of the one of the screens (which points to a button)
TERMINAL_TEXT = {
    "family_not_installed": {
        "en": "The family {family} needs the component {name}, which is not installed. Install it in the app:"
        " App settings > Components, then run this again.",
        "pt": "A família {family} precisa do componente {name}, que não está instalado. Instale no app:"
        " Configurações do app > Componentes, e rode isto de novo.",
    },
    "export_option_type": {
        "en": "--{option} does not apply to the type {type}: --layout is for classes, --format for boxes,"
        " polygons and masks, and --output for the masks of a training set.",
        "pt": "--{option} não vale para o tipo {type}: --layout é para classes, --format para caixas,"
        " polígonos e máscaras, e --output para as máscaras de um conjunto de treinamento.",
    },
}
# instead, when the licence of what is downloaded allows research and other non-commercial use only
NON_COMMERCIAL_STEP = {
    "en": "Its license allows research and other non-commercial use only ({url}). Run again with"
    " --download to accept it and download them.",
    "pt": "A licença só permite pesquisa e outros usos não comerciais ({url}). Rode de novo com"
    " --download para aceitá-la e baixá-los.",
}


class CommandParser(argparse.ArgumentParser):
    """A parser whose own usage and name head the error of a wrong option.

    argparse reports an option no sub-parser knows from the root parser, with its usage and name; here each
    parser (also the sub-parsers it creates) refuses what it does not know itself.
    """

    def parse_known_args(  # type: ignore[override]
        self, args: Sequence[str] | None = None, namespace: argparse.Namespace | None = None
    ) -> tuple[argparse.Namespace, list[str]]:
        """Parse the options, refusing the ones this parser does not know.

        Args:
            args: the arguments; None reads ``sys.argv``.
            namespace: where to put them; None makes a new one.

        Returns:
            The parsed options and no unknown ones: they end the run through ``error``.
        """
        parsed, unknown = super().parse_known_args(args, namespace)
        if unknown:
            self.error(f"unrecognized arguments: {' '.join(unknown)}")
        return parsed, []


Action = Callable[[Transport, argparse.Namespace], object]
Formatter = Callable[[object], str]


def port_option(value: str) -> int:
    """Validate ``--port``.

    Args:
        value: the text of the port.

    Returns:
        The port.

    Raises:
        argparse.ArgumentTypeError: if it is not a whole number from 1024 to 65535.
    """
    try:
        return parse_port(value, "--port")
    except AppError as error:
        raise argparse.ArgumentTypeError(error.translate()) from error


def positive_number(value: str) -> int:
    """Validate an option that is a whole number of 1 or more (``--epochs``, a version number).

    Args:
        value: the text of the number.

    Returns:
        The number.

    Raises:
        argparse.ArgumentTypeError: if it is not a whole number of 1 or more.
    """
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError("a whole number of 1 or more")
    return int(value)


def home_option(value: str) -> Path:
    """Validate ``--home``.

    Args:
        value: the text of the data folder; ``~`` is expanded.

    Returns:
        The absolute path of the folder.

    Raises:
        argparse.ArgumentTypeError: if the text is empty or cannot be a path.
    """
    try:
        return parse_workspace(value)
    except AppError as error:
        raise argparse.ArgumentTypeError(error.translate()) from error


def common_options(inherited: bool = False) -> argparse.ArgumentParser:
    """Build the options every API command takes.

    Args:
        inherited: build them for an action of a command group (``jobs list``): left out, they keep what
            was given before the action (``jobs --port 8095 list``) instead of resetting it.

    Returns:
        A parser to pass as ``parents=``: ``--json``, ``--port`` and ``--home``.
    """
    common = argparse.ArgumentParser(
        add_help=False, argument_default=argparse.SUPPRESS if inherited else None
    )
    common.add_argument("--json", action="store_true", help="print the answer as JSON")
    common.add_argument(
        "--port",
        type=port_option,
        help=f"port of the server ({PORT_DEFAULT}); with none there, it runs the app itself, unless another"
        " instance holds the workspace",
    )
    common.add_argument(
        "--home",
        type=home_option,
        help=HOME_HELP,
    )
    return common


def project_options(inherited: bool = False) -> list[argparse.ArgumentParser]:
    """Build the options of a command that works on a project.

    Args:
        inherited: build them for an action of a command group (see `common_options`).

    Returns:
        The parsers to pass as ``parents=``: ``--json``, ``--port``, ``--home``, the required ``--project``.
    """
    scope = argparse.ArgumentParser(add_help=False)
    scope.add_argument(
        "--project", required=True, type=typed_id, metavar="ID", help="the project id (see projects list)"
    )
    return [common_options(inherited), scope]


def add_type_option(parser: argparse.ArgumentParser) -> None:
    """Add ``--type``, the annotation type a command works on (see `resolve_type` for the default).

    Args:
        parser: the parser of the command.
    """
    parser.add_argument("--type", default=None, type=typed_id, help=TYPE_HELP)


def resolve_type(transport: Transport, args: argparse.Namespace) -> str:
    """Give the annotation type a command works on, and keep it in ``args.type``.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project`` and ``type``, None when it was not given).

    Returns:
        ``--type`` when the project has it; else the only type of the project, or classification when the
        project has several and one of them is classification.

    Raises:
        TypeNotInProject: if ``--type`` names a type the project does not have; the error lists its types.
        TypeChoiceNeeded: if the project has several types, none of them classification.
    """
    project = transport.call("GET", f"/api/projects/{id_segment(args.project)}")
    types = [str(item) for item in project.get("types", [])] if isinstance(project, dict) else []
    if args.type is not None:
        if types and args.type not in types:
            raise TypeNotInProject(str(args.type), ", ".join(types))
    elif len(types) == 1:
        args.type = types[0]
    elif DEFAULT_TYPE in types or not types:
        args.type = DEFAULT_TYPE
    else:
        raise TypeChoiceNeeded(", ".join(types))
    return str(args.type)


def add_device_option(parser: argparse.ArgumentParser) -> None:
    """Add ``--device``, where a job that runs a model works (None leaves the choice to the server).

    Args:
        parser: the parser of the command.
    """
    parser.add_argument("--device", default=None, help=DEVICE_HELP)


def typed_path(text: str) -> Path:
    """Read a path argument, refusing an empty one (``Path("")`` would be the current folder).

    Args:
        text: the argument as typed.

    Returns:
        The path.

    Raises:
        argparse.ArgumentTypeError: if it is empty or only spaces.
    """
    if not text.strip():
        raise argparse.ArgumentTypeError("give a path; an empty one is not the current folder")
    return Path(text)


def typed_id(text: str) -> str:
    """Read an id argument (a project, a job, a type, a copy), refusing an empty one.

    Args:
        text: the argument as typed.

    Returns:
        The id as typed.

    Raises:
        argparse.ArgumentTypeError: if it is empty or only spaces (the path would end in ``/``).
    """
    if not text.strip():
        raise argparse.ArgumentTypeError("give an id; an empty one names nothing")
    return text


def add_no_wait_option(parser: argparse.ArgumentParser, when: str = "") -> None:
    """Add ``--no-wait``, for a command that queues a job: print it and leave, do not follow it.

    Args:
        parser: the parser of the command.
        when: what limits the option (for example ``"with --current"``), for a command that queues a job only
            sometimes; it is added to the help.
    """
    text = "queue the job and print it, do not follow it"
    parser.add_argument("--no-wait", action="store_true", help=f"{text} ({when})" if when else text)


def id_segment(value: str) -> str:
    """Write an id typed by the user as one segment of an API path.

    Args:
        value: the id as typed; a malformed one (with a ``/``, a space) may hold any character.

    Returns:
        The id escaped twice: the server unescapes a path once before it picks the route, so an id with a
        ``/`` still reaches the route and gets the same answer as any unknown id.
    """
    return quote(quote(value, safe=""), safe="")


def local_time(stamp: str) -> str:
    """Write a time the API gives in ISO 8601 as the local date and minute.

    Args:
        stamp: an ISO 8601 time, in UTC with a ``Z`` or an offset (the API's own); naive means UTC too.

    Returns:
        ``YYYY-MM-DD HH:MM`` in the time zone of this machine; ``stamp`` as it is when it is not a time.
    """
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return stamp
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone().strftime("%Y-%m-%d %H:%M")


def columns_text(rows: Sequence[tuple[str, ...]]) -> str:
    """Write rows as columns: each cell but the last padded to the widest of its column, two spaces apart.

    Args:
        rows: the lines (the header first, if any), each with the same number of cells.

    Returns:
        One line per row.
    """
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]) - 1)]
    return "\n".join(
        "  ".join([*(cell.ljust(width) for cell, width in zip(row[:-1], widths, strict=True)), row[-1]])
        for row in rows
    )


def terminal_text(code: str, params: dict[str, object], language: str) -> str | None:
    """Say an error in terminal words when the text of the screens points to a button.

    Args:
        code: the error code.
        params: its values; a value per language (``{"pt": ..., "en": ...}``) is read in ``language``.
        language: ``pt`` or ``en``.

    Returns:
        The text, or None when the code has no terminal text.
    """
    texts = TERMINAL_TEXT.get(code)
    if texts is None:
        return None
    values = {
        name: (value.get(language) or value.get("en")) if isinstance(value, dict) else value
        for name, value in params.items()
    }
    values.setdefault("name", values.get("extra", ""))
    values.setdefault("family", "")
    return texts.get(language, texts["en"]).format(**values)


def fail(error: ApiError | AppError, language: str, as_json: bool) -> int:
    """Print an error and give the exit code.

    Args:
        error: what the API or the settings refused with.
        language: the language of the text.
        as_json: whether stderr gets JSON.

    Returns:
        ``FAILED``.
    """
    if isinstance(error, ApiError):
        code, text, params = error.code, error.detail, error.params
    else:
        code, text, params = error.code, error.translate(language), error.public_params
    text = terminal_text(code, params, language) or text
    if as_json:
        print(json.dumps({"error": {"code": code, "detail": text, "params": params}}), file=sys.stderr)
    else:
        step = NEXT_STEP.get(code, {})
        if step and params.get("non_commercial"):
            step = {
                key: line.format(url=params.get("licence_url", ""))
                for key, line in NON_COMMERCIAL_STEP.items()
            }
        line = step.get(language, step["en"]).format(**params) if step else ""
        print(f"{text}\n{line}" if step else text, file=sys.stderr)
    return FAILED


def held_here(error: WorkspaceInUse, port: int) -> bool:
    """Tell whether the holder of the workspace may be a server of this machine that is still starting.

    Args:
        error: the refusal of the workspace.
        port: the port the command asked.

    Returns:
        True when the holder runs on this machine and serves the asked port.
    """
    return bool(error.params["host"] == socket.gethostname() and error.params["port"] == port)


def held_refusal(error: WorkspaceInUse, port: int) -> AppError:
    """Say why a command cannot use the workspace another instance holds.

    Args:
        error: the refusal of the workspace; its ``port`` is the one the holder serves the app on, if any.
        port: the port the command asked.

    Returns:
        ``ServerOnOtherHost`` when the holder runs on another machine (its port cannot be waited for from
        here), ``error`` itself when the holder serves nothing (another command), ``ServerOnOtherPort``
        when it serves on another port, else ``ServerNotListening`` (it serves on this port but does not
        answer).
    """
    if error.params["host"] != socket.gethostname():
        return ServerOnOtherHost(error.params["host"])
    served = error.params["port"]
    if served is None:
        return error
    if served != port:
        return ServerOnOtherPort(port, served)
    return ServerNotListening(port, error.params["pid"], error.params["host"])


@contextmanager
def queue_only(transport: Transport, args: argparse.Namespace) -> Iterator[bool]:
    """Keep the app a command runs inside itself from starting the job the command queues with ``--no-wait``.

    A command that asks for the job to run on another machine (``--run-on``) waits for its own jobs, so it is
    left alone.

    Args:
        transport: the connection to the API.
        args: the parsed options (``no_wait``, and ``run_on`` for the commands that have it).

    Yields:
        True when the jobs only wait (no server runs and ``--no-wait`` was given), else False.
    """
    waits = getattr(args, "no_wait", False) is False or getattr(args, "run_on", None) is not None
    if waits or not isinstance(transport, InProcessTransport):
        yield False
        return
    with transport.hold_jobs():
        yield True


def run_command(args: argparse.Namespace, action: Action, formatter: Formatter) -> int:
    """Connect to the API, run the action and print its result.

    Args:
        args: the parsed options (``json``, ``port`` and the ones of the action).
        action: what to ask of the API; it gets the transport and the options and returns JSON.
        formatter: turns the JSON into the lines of the plain output.

    Returns:
        The exit code.
    """
    try:
        settings = load_settings()
    except AppError as error:
        return fail(error, "en", args.json)
    if args.port is not None:
        settings = replace(settings, port=args.port)
    try:
        with connect(settings) as transport, queue_only(transport, args) as queued_only:
            result = action(transport, args)
    except WorkspaceInUse as error:
        if held_here(error, settings.port) and wait_for_server(settings):  # it was only starting
            return run_command(args, action, formatter)
        return fail(held_refusal(error, settings.port), settings.language, args.json)
    except (ApiError, AppError) as error:
        return fail(error, settings.language, args.json)
    print(json.dumps(result, indent=2) if args.json else formatter(result))
    if queued_only:
        print(f"No app runs on port {settings.port}: the job starts when 'serve' runs.", file=sys.stderr)
    return FAILED if job_failed(result) else OK
