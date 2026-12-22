"""The single entry point of every worker: ``<ml_python> run.py <run_dir>/spec.json``.

It runs in the ML Python as a script, so it never imports the server package: only the standard library and
the neighbour ``_protocol``. It reads the spec, loads the worker module of the family named there (by file
path), says ``hello``, calls the operation and ends with exactly one ``done`` or ``error`` line. The exit code
is 0 after ``done`` and 1 after ``error``. From the start to the final line the session writes a ``heartbeat``
line every ``spec["heartbeat_interval"]`` seconds (``HEARTBEAT_INTERVAL`` when the spec has none).

The family module defines a class ``Family`` built with ``Family(spec)`` and one method per operation
(``self_check``, ``embed``, ...) that takes the session and returns the JSON result.
"""

import hashlib
import importlib.util
import json
import platform
import sys
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any

import _protocol

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
HEARTBEAT_INTERVAL = 30.0  # seconds between two heartbeat lines when the spec does not say


class WorkerFailure(Exception):
    """A failure the worker reports with a code (``family_not_found``, ``device_unavailable``...).

    Args:
        code: the error code.
        params: values for its text.
    """

    def __init__(self, code: str, params: dict[str, Any]) -> None:
        super().__init__(code)
        self.code = code
        self.params = params


def file_sha256(path: Path) -> str:
    """Hash a file.

    Args:
        path: the file.

    Returns:
        The hex SHA-256 of its bytes.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path: Path, family: str) -> ModuleType:
    """Load the worker module of a family from its file.

    Args:
        path: the ``.py`` file.
        family: the family id (for the error).

    Returns:
        The module.

    Raises:
        WorkerFailure: ``family_not_found`` if the file does not exist or cannot be loaded.
    """
    spec = importlib.util.spec_from_file_location(f"family_{family.replace('-', '_')}", path)
    if not path.is_file() or spec is None or spec.loader is None:
        raise WorkerFailure("family_not_found", {"family": family})
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(spec: dict[str, Any], session: Any) -> dict[str, Any]:
    """Say hello and run the operation of the spec.

    Args:
        spec: the content of ``spec.json``.
        session: the protocol session.

    Returns:
        The result of the operation.

    Raises:
        WorkerFailure: when the spec cannot be served (wrong protocol, unknown family or operation).
    """
    if spec.get("protocol") != _protocol.PROTOCOL_VERSION:
        raise WorkerFailure(
            "worker_protocol_mismatch",
            {"found": spec.get("protocol"), "supported": _protocol.PROTOCOL_VERSION},
        )
    family_id = str(spec.get("family", ""))
    worker_path = Path(str(spec.get("worker", "")))
    module = load_module(worker_path, family_id)
    session.send(
        _protocol.HELLO,
        protocol=_protocol.PROTOCOL_VERSION,
        python=platform.python_version(),
        pid=_protocol.process_id(),
        device=str(spec.get("device", "cpu")),
        threads=int(spec.get("threads") or 0),
        family=family_id,
        family_version=int(spec.get("family_version") or 0),
        worker_sha256=file_sha256(worker_path),
    )
    family = module.Family(spec)
    operation = getattr(family, str(spec.get("op", "")), None)
    if operation is None:
        raise WorkerFailure("worker_operation_unknown", {"family": family_id, "op": spec.get("op")})
    result: dict[str, Any] = operation(session)
    return result


def main(argv: list[str]) -> int:
    """Run a worker from the command line.

    Args:
        argv: the arguments after the script name: the path of ``spec.json``.

    Returns:
        The exit code.
    """
    if len(argv) != 1:
        sys.stderr.write("usage: run.py <spec.json>\n")
        return EXIT_USAGE
    spec: dict[str, Any] = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    session = _protocol.stdout_session(
        str(spec.get("job", "")), spec.get("cancel_file"), spec.get("stop_file")
    )
    interval = spec.get("heartbeat_interval")
    session.start_heartbeat(HEARTBEAT_INTERVAL if interval is None else float(interval))
    try:
        result = run(spec, session)
    except WorkerFailure as failure:
        session.stop_heartbeat()
        session.send(
            _protocol.ERROR, code=failure.code, params=failure.params, message=str(failure), fatal=True
        )
        return EXIT_ERROR
    except Exception as error:  # any failure of a family becomes one error line; the traceback goes to stderr
        traceback.print_exc()
        session.stop_heartbeat()
        session.send(
            _protocol.ERROR,
            code="worker_error",
            params={"error": type(error).__name__},
            message=str(error),
            fatal=True,
        )
        return EXIT_ERROR
    session.stop_heartbeat()
    session.send(_protocol.DONE, result={**result, "cancelled": session.cancelled()})
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
