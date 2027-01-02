import io
import logging
import runpy
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest
import uvicorn

from continuous_learning import __version__, cli
from continuous_learning.cli import build_parser, main
from continuous_learning.cli_api import runner
from continuous_learning.cli_api.transport import ApiError
from continuous_learning.core.errors_projects import DiskFull, WorkspaceInUse
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.catalog import components as catalog_components
from continuous_learning.ml.core import bench, bench_interactive

OPTIONS: list[dict] = []
FAMILY_CALLS: list[tuple] = []


def test_version_flag_prints_the_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_main_without_arguments_succeeds():
    assert main([]) == 0


def test_the_output_is_utf8_so_quotes_survive_a_pipe_on_windows(monkeypatch):
    piped = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", piped)
    monkeypatch.setattr(sys, "stderr", io.StringIO())  # a stream that cannot be reconfigured is left as it is
    cli.utf8_output()
    assert piped.encoding == "utf-8"
    print("“Suggest again”", file=piped)
    piped.flush()
    assert "“Suggest again”".encode() in piped.buffer.getvalue()


def test_unknown_option_is_rejected(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--nope"])
    assert exit_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_parser_program_name():
    assert build_parser().prog == "continuous-learning"


def test_python_dash_m_runs_the_command_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["continuous-learning", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("continuous_learning", run_name="__main__")
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_the_command_line_starts_without_reading_the_web_app_or_the_server():
    # --help, --version and the commands that ask a running server wait for neither the web app nor uvicorn
    script = (
        "import sys, continuous_learning.cli\n"
        "print('continuous_learning.web.app' in sys.modules, 'uvicorn' in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False False"


LIGHT_COMMANDS_FORBIDDEN = (
    "numpy",
    "asyncio",
    "importlib.metadata",
    "continuous_learning.ml.catalog.families",
    "continuous_learning.ml.envs.devices",
    "continuous_learning.ml.core.runner",
)


def test_help_and_stop_do_not_load_the_ml_code_asyncio_or_the_metadata(tmp_path):
    # only the command that measures (bench) needs the ML code, and only a command run without a server needs
    # asyncio; --help and stop answer without them or the package metadata (only --version reads it)
    script = (
        "import sys, continuous_learning.cli as cli\n"
        "for argv in (['--help'], ['stop', '--port', '1', '--home', sys.argv[1]]):\n"
        "    try:\n"
        "        cli.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        f"print([name for name in {LIGHT_COMMANDS_FORBIDDEN!r} if name in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, encoding="utf-8", check=True
    )
    assert done.stdout.strip().splitlines()[-1] == "[]"


class FakeThread:
    """Stands in for ``threading.Thread``: records the call and runs the target at ``start``."""

    created: list["FakeThread"] = []

    def __init__(self, target, args=(), daemon=False):
        self.target, self.args, self.daemon = target, args, daemon
        FakeThread.created.append(self)

    def start(self):
        self.target(*self.args)


SERVED: list[dict] = []


def fake_config(app, **options):
    """Stands in for ``uvicorn.Config``: keeps the app and the options."""
    return {"app": app, **options}


class FakeServer:
    """Stands in for ``uvicorn.Server``: ``run`` records the config instead of serving."""

    def __init__(self, config):
        self.config = config
        self.should_exit = False
        self.started = True

    def run(self):
        SERVED.append({**self.config, "server": self})


class InterruptedServer(FakeServer):
    """Stands in for ``uvicorn.Server`` after Ctrl+C: it raises the interrupt once it has shut down."""

    def run(self):
        raise KeyboardInterrupt


@pytest.fixture
def served(monkeypatch, tmp_path):
    """Run ``serve`` without a real server: the uvicorn server only records its arguments."""
    calls = SERVED
    calls.clear()
    monkeypatch.setenv("CONTINUOUS_LEARNING_HOME", str(tmp_path / "ws"))
    monkeypatch.delenv("CONTINUOUS_LEARNING_PORT", raising=False)
    monkeypatch.delenv("CONTINUOUS_LEARNING_LANGUAGE", raising=False)
    monkeypatch.delenv("CONTINUOUS_LEARNING_LOG_LEVEL", raising=False)
    monkeypatch.setattr(cli, "port_in_use", lambda host, port: False)  # a real server may hold the port
    monkeypatch.setattr(cli, "health_of", lambda settings: None)  # nor does it answer for a real app
    monkeypatch.setattr(uvicorn, "Config", fake_config)
    monkeypatch.setattr(uvicorn, "Server", FakeServer)
    monkeypatch.setattr(cli, "setup_logging", lambda workspace, level: calls.append({"log": level}))
    return calls


def test_serve_runs_uvicorn_on_loopback_with_the_default_port(served):
    assert main(["serve"]) == 0
    log, call = served
    assert log == {"log": "info"}
    assert (call["log_level"], call["log_config"]) == ("info", None)
    assert call["timeout_graceful_shutdown"] == cli.GRACEFUL_SECONDS  # a browser never holds the exit
    assert (call["host"], call["port"]) == ("127.0.0.1", 8095)
    assert call["app"].state.settings.port == 8095
    assert call["app"].state.warm is True
    assert call["app"].state.server is call["server"]  # what the stop route asks to exit


def test_serve_stops_cleanly_when_the_server_raises_the_interrupt_after_shutdown(served, monkeypatch):
    monkeypatch.setattr(uvicorn, "Server", InterruptedServer)
    assert main(["serve"]) == 0


def test_serve_home_option_sets_the_data_folder_of_the_run(served, tmp_path):
    assert main(["serve", "--home", str(tmp_path / "other")]) == 0
    assert served[-1]["app"].state.settings.workspace == tmp_path / "other"
    assert (tmp_path / "other").is_dir() and not (tmp_path / "ws").exists()


def test_without_home_the_environment_variable_still_sets_the_data_folder(served, tmp_path):
    assert main(["serve"]) == 0
    assert served[-1]["app"].state.settings.workspace == tmp_path / "ws"


def test_api_commands_and_bench_take_the_home_option(tmp_path):
    parser = build_parser()
    for argv in (["projects", "list"], ["bench"], ["stop"], ["jobs", "list"]):
        args = parser.parse_args([*argv, "--home", str(tmp_path / "h")])
        assert args.home == tmp_path / "h"


def test_serve_port_option_sets_the_port_of_the_server_and_the_guard(served):
    assert main(["serve", "--port", "8096"]) == 0
    assert served[-1]["port"] == 8096
    assert served[-1]["app"].state.settings.port == 8096


def test_serve_port_comes_from_the_environment(served, monkeypatch):
    monkeypatch.setenv("CONTINUOUS_LEARNING_PORT", "9001")
    main(["serve"])
    assert served[-1]["port"] == 9001


@pytest.mark.parametrize("port", ["80", "70000", "abc", ""])
def test_serve_rejects_an_invalid_port(served, capsys, port):
    with pytest.raises(SystemExit) as exit_info:
        main(["serve", "--port", port])
    assert exit_info.value.code == 2
    assert "port" in capsys.readouterr().err.lower()
    assert served == []


def test_serve_host_option_listens_on_all_interfaces_for_a_container(served, monkeypatch, caplog):
    monkeypatch.setenv("CONTINUOUS_LEARNING_CONTAINER", "1")
    assert main(["serve", "--host", "0.0.0.0"]) == 0
    assert served[-1]["host"] == "0.0.0.0"
    assert served[-1]["app"].state.settings.host == "127.0.0.1"  # the guard still accepts only loopback names
    assert cli.OPEN_HOST_WARNING in caplog.text


@pytest.mark.parametrize("flag", [None, "0", ""])
def test_serve_refuses_all_interfaces_outside_the_container(served, monkeypatch, capsys, flag):
    if flag is None:
        monkeypatch.delenv("CONTINUOUS_LEARNING_CONTAINER", raising=False)
    else:
        monkeypatch.setenv("CONTINUOUS_LEARNING_CONTAINER", flag)
    with pytest.raises(SystemExit) as exit_info:
        main(["serve", "--host", "0.0.0.0"])
    assert exit_info.value.code == 2
    error = capsys.readouterr().err
    assert "CONTINUOUS_LEARNING_CONTAINER=1" in error
    assert "usage: continuous-learning serve" in error
    assert served == []


def test_a_wrong_option_shows_the_usage_of_the_command_that_failed(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["archive", "export", "--no-images"])
    assert exit_info.value.code == 2
    assert "usage: continuous-learning archive export" in capsys.readouterr().err


@pytest.mark.parametrize("host", ["192.168.0.10", "::", "localhost"])
def test_serve_host_option_accepts_only_loopback_or_all_interfaces(served, capsys, host):
    with pytest.raises(SystemExit) as exit_info:
        main(["serve", "--host", host])
    assert exit_info.value.code == 2
    assert "--host" in capsys.readouterr().err
    assert served == []


def test_serve_with_an_invalid_environment_prints_the_error(served, monkeypatch, capsys):
    monkeypatch.setenv("CONTINUOUS_LEARNING_LANGUAGE", "xx")
    assert main(["serve"]) == 1
    assert "xx" in capsys.readouterr().err
    assert served == []


def test_serve_says_so_when_the_workspace_is_in_use(served, tmp_path, capsys):
    root = logging.getLogger()
    held = root.handlers[:]
    root.handlers.clear()  # a command line process has no handler: warnings would reach the last resort
    try:
        with Workspace.open(tmp_path / "ws"):
            assert main(["serve"]) == 1
    finally:
        root.handlers[:] = held
    err = capsys.readouterr().err
    assert "in use" in err and "Traceback" not in err
    assert "workspace_in_use" not in err  # only the message, never the raw log line with the path
    assert served == []


def refuse_to_open(root):
    raise DiskFull(root)


def test_serve_prints_the_translated_error_when_the_workspace_cannot_be_opened(served, monkeypatch, capsys):
    monkeypatch.setattr(Workspace, "open", staticmethod(refuse_to_open))
    assert main(["serve"]) == 1
    err = capsys.readouterr().err
    assert "disk" in err.lower() and "Traceback" not in err
    assert served == []


class RefusedServer(FakeServer):
    """Stands in for ``uvicorn.Server`` when a command took the data folder while the app was starting."""

    def run(self):
        self.config["app"].state.refusal = WorkspaceInUse(Path("ws"), 7, "host")


def test_serve_says_in_one_line_when_a_command_takes_the_workspace_while_it_starts(
    served, monkeypatch, capsys
):
    monkeypatch.setattr(uvicorn, "Server", RefusedServer)
    assert main(["serve"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "in use" in err and "Traceback" not in err


def test_serve_names_the_address_of_the_app_of_the_data_folder_on_another_port(served, tmp_path, capsys):
    with Workspace.open(tmp_path / "ws", port=18403):
        assert main(["serve", "--port", "18404"]) == 1
    err = capsys.readouterr().err
    assert "this data folder on port 18403" in err and "http://127.0.0.1:18403" in err
    assert served == []


def test_serve_says_so_when_the_port_is_taken_and_creates_nothing(served, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "port_in_use", lambda host, port: True)
    assert main(["serve", "--port", "8128"]) == 1
    err = capsys.readouterr().err
    assert "Port 8128 is already in use" in err and "--port" in err
    assert served == []
    assert not (tmp_path / "ws").exists()


def test_serve_names_the_address_when_this_app_already_runs_on_the_port(served, monkeypatch, capsys):
    monkeypatch.setattr(cli, "port_in_use", lambda host, port: True)
    monkeypatch.setattr(cli, "health_of", lambda settings: {"status": "ok"})
    assert main(["serve", "--port", "8128"]) == 1
    err = capsys.readouterr().err
    assert "already running on port 8128" in err and "http://127.0.0.1:8128" in err
    assert "another program" not in err and served == []


def test_serve_port_message_follows_the_language_setting(served, monkeypatch, capsys):
    monkeypatch.setenv("CONTINUOUS_LEARNING_LANGUAGE", "pt")
    monkeypatch.setattr(cli, "port_in_use", lambda host, port: True)
    assert main(["serve"]) == 1
    assert "já está em uso" in capsys.readouterr().err


def test_serve_message_follows_the_language_setting(served, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONTINUOUS_LEARNING_LANGUAGE", "pt")
    with Workspace.open(tmp_path / "ws"):
        assert main(["serve"]) == 1
    assert "pasta de dados está em uso" in capsys.readouterr().err


def test_serve_releases_the_workspace_before_starting_the_server(served, tmp_path):
    main(["serve"])
    with Workspace.open(tmp_path / "ws"):  # the check did not keep the lock
        pass


def test_serve_says_at_once_that_it_is_starting(served, capsys):
    assert main(["serve", "--port", "8096"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Starting, this can take a minute. The app will be at http://127.0.0.1:8096")
    assert "Ready: open http://127.0.0.1:8096" in out


def test_serve_says_it_is_starting_in_the_chosen_language(served, monkeypatch, capsys):
    monkeypatch.setenv("CONTINUOUS_LEARNING_LANGUAGE", "pt")
    assert main(["serve"]) == 0
    assert capsys.readouterr().out.startswith("Iniciando, isso pode levar um minuto.")


def test_serve_open_hands_the_server_to_a_background_opener(served, monkeypatch):
    FakeThread.created.clear()
    opened: list[str] = []
    monkeypatch.setattr(cli.threading, "Thread", FakeThread)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url) or True)
    assert main(["serve", "--port", "8096", "--open"]) == 0
    assert opened == ["http://127.0.0.1:8096"]
    thread = FakeThread.created[0]
    assert thread.target is cli.announce_when_listening and thread.daemon
    assert thread.args[0] is served[-1]["server"]
    assert thread.args[3] is True


class SlowServer:
    """A server that starts listening only after some looks, as a slow start does."""

    def __init__(self, looks, should_exit=False):
        self.looks, self.should_exit, self.polls = looks, should_exit, 0

    @property
    def started(self):
        self.polls += 1
        return self.polls > self.looks


def test_announce_when_listening_waits_for_the_server_before_opening(monkeypatch, capsys):
    events: list[str] = []
    server = SlowServer(looks=5)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: events.append("wait"))
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: events.append("open") or True)
    assert cli.announce_when_listening(server, "http://127.0.0.1:1", "en", True) is True
    assert events == ["wait"] * 5 + ["open"]
    assert capsys.readouterr().out == "Ready: open http://127.0.0.1:1\n"


def test_announce_when_listening_does_not_open_the_browser_unless_asked(monkeypatch, capsys):
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: pytest.fail("browser opened"))
    assert cli.announce_when_listening(SlowServer(looks=0), "http://127.0.0.1:1", "pt", False) is True
    assert capsys.readouterr().out == "Pronto: abra http://127.0.0.1:1\n"


def test_announce_when_listening_gives_up_when_the_server_never_starts(monkeypatch):
    clock = iter(range(0, 10_000))
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(clock) * 10.0)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: pytest.fail("browser opened"))
    assert cli.announce_when_listening(SlowServer(looks=10**9), "http://127.0.0.1:1", "en", True) is False


def test_announce_when_listening_gives_up_when_the_server_is_asked_to_exit(monkeypatch):
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: pytest.fail("kept waiting"))
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: pytest.fail("browser opened"))
    assert (
        cli.announce_when_listening(
            SlowServer(looks=10**9, should_exit=True), "http://127.0.0.1:1", "en", True
        )
        is False
    )


def test_serve_without_open_does_not_touch_the_browser(served, monkeypatch):
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: pytest.fail("browser opened"))
    assert main(["serve"]) == 0


def test_main_without_a_command_prints_the_help(capsys):
    assert main([]) == 0
    assert "serve" in capsys.readouterr().out


def leaf_parsers(parser):
    """Give the name and the parser of every command that runs, going down through the groups of actions."""
    found = []
    for action in parser._subparsers._group_actions if parser._subparsers else []:
        for name, sub in action.choices.items():
            found += leaf_parsers(sub) if sub._subparsers else [(f"{parser.prog} {name}", sub)]
    return found


def test_every_command_has_a_description_in_its_help():
    missing = [name for name, sub in leaf_parsers(build_parser()) if not sub.description]
    assert not missing, f"commands with no description in --help: {missing}"


def test_every_option_value_has_a_short_name_in_its_help():
    long_names = [
        f"{name} {action.option_strings[-1]}"
        for name, sub in leaf_parsers(build_parser())
        for action in sub._actions
        if action.option_strings and action.nargs != 0 and action.metavar is None and action.choices is None
        if "_" in action.dest or action.dest != action.option_strings[-1].lstrip("-")
    ]
    assert not long_names, f"options shown as TASK_NAME or TYPES instead of NAME or TYPE: {long_names}"


def test_bench_measures_with_the_fake_backbone(tmp_path, monkeypatch, capsys, fake_components):
    monkeypatch.setenv("CONTINUOUS_LEARNING_HOME", str(tmp_path / "ws"))
    monkeypatch.delenv("CONTINUOUS_LEARNING_ML_PYTHON", raising=False)
    monkeypatch.setattr(catalog_components, "Components", lambda: fake_components)
    assert main(["bench", "--device", "cpu", "--n", "3", "--component", "fakenet-t"]) == 0
    assert "images/s (3 images, generated" in capsys.readouterr().out
    assert (tmp_path / "ws" / "bench.json").is_file()


def measured_family(*args):
    """Stand in for a family bench: keep the arguments, give a result."""
    FAMILY_CALLS.append(args)
    return {"images_per_second": 1.5, "predicted": 20, "source": "generated", "peak_ram_mb": 900}


def test_bench_of_a_family_prints_its_result(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONTINUOUS_LEARNING_HOME", str(tmp_path / "ws"))
    monkeypatch.delenv("CONTINUOUS_LEARNING_ML_PYTHON", raising=False)
    FAMILY_CALLS.clear()
    monkeypatch.setattr(bench, "run_family_bench", measured_family)
    assert main(["bench", "--family", "det-matching-ntt", "--device", "cpu"]) == 0
    assert "1.50 images/s (20 images, generated), peak RAM 900 MB" in capsys.readouterr().out
    assert FAMILY_CALLS[0][4:7] == ("det-matching-ntt", "cpu", 20)


def measured_clicks(*args, **options):
    """Stand in for the click-to-segment bench: keep the arguments, give a result."""
    FAMILY_CALLS.append(args)
    OPTIONS.append(options)
    return {
        "encode_seconds": 1.25,
        "decode_seconds": 0.05,
        "encoded": 20,
        "source": "generated",
        "clicks_to_90": None,
        "reached_90": None,
        "peak_ram_mb": 800,
    }


def test_bench_of_click_to_segment_prints_the_encoder_and_the_decoder(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONTINUOUS_LEARNING_HOME", str(tmp_path / "ws"))
    monkeypatch.delenv("CONTINUOUS_LEARNING_ML_PYTHON", raising=False)
    FAMILY_CALLS.clear()
    OPTIONS.clear()
    monkeypatch.setattr(bench_interactive, "run_interactive_bench", measured_clicks)
    assert main(["bench", "--family", "int-sam21", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert "encoder 1.25 s/image (20 images, generated), decoder 50 ms/click, peak RAM 800 MB" in out
    assert FAMILY_CALLS[0][3:5] == ("cpu", 20) and OPTIONS[0] == {"family": "int-sam21"}


def test_bench_of_the_fine_edges_family_names_its_family(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONTINUOUS_LEARNING_HOME", str(tmp_path / "ws"))
    monkeypatch.delenv("CONTINUOUS_LEARNING_ML_PYTHON", raising=False)
    OPTIONS.clear()
    monkeypatch.setattr(bench_interactive, "run_interactive_bench", measured_clicks)
    assert main(["bench", "--family", "int-samhq", "--device", "cpu"]) == 0
    assert OPTIONS[0] == {"family": "int-samhq"}


def test_bench_of_the_fast_mode_names_its_family(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONTINUOUS_LEARNING_HOME", str(tmp_path / "ws"))
    monkeypatch.delenv("CONTINUOUS_LEARNING_ML_PYTHON", raising=False)
    OPTIONS.clear()
    monkeypatch.setattr(bench_interactive, "run_interactive_bench", measured_clicks)
    assert main(["bench", "--family", "int-mobilesam", "--device", "cpu"]) == 0
    assert OPTIONS[0] == {"family": "int-mobilesam"}


def test_the_click_to_segment_line_names_the_clicks_when_measured():
    result = {**measured_clicks(), "encode_seconds": None, "clicks_to_90": 2.5, "reached_90": "3/4"}
    assert cli.interactive_line(result) == (
        "encoder - s/image (20 images, generated), decoder 50 ms/click, 2.5 clicks to IoU 0.9 (3/4 reached),"
        " peak RAM 800 MB"
    )


def test_bench_explains_why_it_cannot_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONTINUOUS_LEARNING_HOME", str(tmp_path / "ws"))
    monkeypatch.setenv("CONTINUOUS_LEARNING_ML_PYTHON", sys.executable)
    assert main(["bench", "--component", "nothing"]) == 1
    assert "nothing" in capsys.readouterr().err


def test_bench_refuses_a_bad_count(capsys):
    with pytest.raises(SystemExit):
        main(["bench", "--n", "0"])
    assert "whole number" in capsys.readouterr().err


def test_serve_log_level_option_sets_the_log_and_uvicorn(served):
    assert main(["serve", "--log-level", "warning"]) == 0
    assert served[0] == {"log": "warning"}
    assert served[1]["log_level"] == "warning"


def test_serve_rejects_an_unknown_log_level(served):
    with pytest.raises(SystemExit):
        main(["serve", "--log-level", "loud"])
    assert served == []


class UnknownProject:
    """A connection that records the paths and answers as the API does for a project that does not exist."""

    def __init__(self, paths):
        self.paths = paths

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def call(self, method, path, body=None):
        self.paths.append(path)
        raise ApiError(404, "project_not_found", "This project does not exist.")


@pytest.mark.parametrize(
    "argv",
    [
        ["projects", "delete", "{id}"],
        ["learn", "--project", "{id}"],
        ["measure", "--project", "{id}", "--model", "1"],
        ["versions", "--project", "{id}"],
        ["versions", "--project", "{id}", "--current", "1"],
        ["suggest", "--project", "{id}"],
        ["notes", "--project", "{id}"],
        ["export", "--project", "{id}", "out"],
        ["export", "--project", "{id}", "--training-set", "out"],
        ["export", "--project", "{id}", "--model", "1", "out"],
        ["export", "--project", "{id}", "--results", "out"],
        ["archive", "export", "--project", "{id}", "out"],
        ["import", "images", "--project", "{id}", "."],
        ["trash", "restore", "{id}"],
        ["trash", "purge", "{id}"],
        ["jobs", "cancel", "{id}"],
    ],
)
@pytest.mark.parametrize("malformed", ["x/y", "../x"])
def test_a_malformed_id_gets_the_answer_of_an_unknown_one_from_every_command(
    argv, malformed, monkeypatch, capsys
):
    paths: list[str] = []
    monkeypatch.setattr(runner, "connect", lambda settings: UnknownProject(paths))
    command = [word.replace("{id}", malformed) for word in argv]
    assert main([*command, "--port", "8128"]) == 1
    assert "This project does not exist." in capsys.readouterr().err
    assert paths
    assert all(malformed not in unquote(path) for path in paths)
