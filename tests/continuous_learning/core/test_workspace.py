import json
import os
import socket
import subprocess
import sys
import threading

import pytest

from continuous_learning.core import workspace as ws
from continuous_learning.core.errors_projects import DamagedFile, UnsupportedFormatVersion, WorkspaceInUse
from continuous_learning.core.workspace import LockInfo, Workspace, served_port, workspace_key


def write_lock(root, pid, host=None, started=0.0):
    root.mkdir(parents=True, exist_ok=True)
    data = {"pid": pid, "host": host or socket.gethostname(), "started": started}
    (root / "workspace.lock").write_text(json.dumps(data), encoding="utf-8")


def dead_pid():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def lose_to_owner(root):
    def lose(self):
        write_lock(root, os.getpid(), started=ws.current_lock_info().started)
        raise FileExistsError

    return lose


def lose_to_nobody(self):
    raise FileExistsError


def test_open_creates_the_files_and_the_lock(tmp_path):
    root = tmp_path / "ws"
    with Workspace.open(root) as workspace:
        data = json.loads((root / "workspace.json").read_text(encoding="utf-8"))
        assert data["format_version"] == 1 and data["counters"] == {} and data["created"]
        lock = ws.read_lock(workspace.lock_path)
        assert lock == LockInfo(os.getpid(), socket.gethostname(), lock.started)
    assert not (root / "workspace.lock").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no owner-only mode bits")
def test_a_new_folder_is_private_and_an_existing_one_keeps_its_mode(tmp_path):
    with Workspace.open(tmp_path / "new"):
        assert (tmp_path / "new").stat().st_mode & 0o777 == ws.PRIVATE_MODE
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    with Workspace.open(shared):
        assert shared.stat().st_mode & 0o777 == 0o755


def test_a_second_open_is_refused_while_the_first_is_open(tmp_path):
    with Workspace.open(tmp_path):
        with pytest.raises(WorkspaceInUse) as caught:
            Workspace.open(tmp_path)
    assert caught.value.code == "workspace_in_use"
    assert (caught.value.params["pid"], caught.value.params["port"]) == (os.getpid(), None)
    Workspace.open(tmp_path).close()  # free again after the close


def test_a_server_writes_its_port_in_the_lock_and_a_second_open_is_told_it(tmp_path):
    with Workspace.open(tmp_path, port=18400) as workspace:
        assert ws.read_lock(workspace.lock_path).port == 18400
        with pytest.raises(WorkspaceInUse) as caught:
            Workspace.open(tmp_path)
    assert caught.value.params["port"] == 18400


def test_served_port_names_only_the_port_of_a_live_server(tmp_path):
    assert served_port(tmp_path) is None  # no lock
    with Workspace.open(tmp_path, port=18401):
        assert served_port(tmp_path) == 18401
    with Workspace.open(tmp_path):
        assert served_port(tmp_path) is None  # held by a process that serves nothing
    gone = {"pid": 4_000_000, "host": socket.gethostname(), "started": 0.0, "port": 18402}
    (tmp_path / "workspace.lock").write_text(json.dumps(gone), encoding="utf-8")
    assert served_port(tmp_path) is None  # an orphan


def test_close_twice_and_close_keeps_a_foreign_lock(tmp_path):
    workspace = Workspace.open(tmp_path)
    workspace.close()
    write_lock(tmp_path, pid=os.getpid() + 1, started=1.0)
    workspace.close()
    assert (tmp_path / "workspace.lock").exists()


def test_lock_of_a_dead_process_is_taken_over(tmp_path):
    write_lock(tmp_path, dead_pid())
    with Workspace.open(tmp_path) as workspace:
        assert ws.read_lock(workspace.lock_path).pid == os.getpid()


def test_lock_with_another_start_time_is_taken_over(tmp_path):
    write_lock(tmp_path, os.getpid(), started=ws.current_lock_info().started - 3600)
    Workspace.open(tmp_path).close()


def test_damaged_lock_is_taken_over(tmp_path):
    (tmp_path / "workspace.lock").write_text("{not json", encoding="utf-8")
    Workspace.open(tmp_path).close()


def test_lock_of_another_host_is_respected(tmp_path):
    write_lock(tmp_path, dead_pid(), host="other-machine")
    with pytest.raises(WorkspaceInUse) as caught:
        Workspace.open(tmp_path)
    assert caught.value.params["host"] == "other-machine"


def test_losing_the_race_for_the_lock_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(Workspace, "_create_lock", lose_to_owner(tmp_path))
    with pytest.raises(WorkspaceInUse):
        Workspace.open(tmp_path)


def test_race_with_an_unreadable_winner_reports_no_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(Workspace, "_create_lock", lose_to_nobody)
    with pytest.raises(WorkspaceInUse) as caught:
        Workspace.open(tmp_path)
    assert caught.value.params["pid"] == 0


class OpenSecondOnce:
    """Stands in for ``is_alive``: opens a second workspace right after the first one read the orphan."""

    def __init__(self, root):
        self.root = root
        self.opened = []
        self.real = ws.is_alive
        self.done = False

    def __call__(self, info):
        if not self.done:
            self.done = True
            self.opened.append(Workspace.open(self.root))
        return self.real(info)


def test_two_processes_that_found_the_same_orphan_never_both_win(tmp_path, monkeypatch):
    write_lock(tmp_path, dead_pid())
    second = OpenSecondOnce(tmp_path)
    monkeypatch.setattr(ws, "is_alive", second)
    with pytest.raises(WorkspaceInUse):
        Workspace.open(tmp_path)
    assert len(second.opened) == 1
    assert ws.read_lock(tmp_path / "workspace.lock").pid == os.getpid()
    assert not (tmp_path / ws.TAKEOVER_FILE).exists()
    second.opened[0].close()


def test_a_takeover_marker_left_by_a_crash_expires(tmp_path):
    write_lock(tmp_path, dead_pid())
    marker = tmp_path / ws.TAKEOVER_FILE
    marker.touch()
    with pytest.raises(WorkspaceInUse):
        Workspace.open(tmp_path)
    marker.touch()
    old = marker.stat().st_mtime - ws.TAKEOVER_TIMEOUT - 1
    os.utime(marker, (old, old))
    with Workspace.open(tmp_path) as workspace:
        assert ws.read_lock(workspace.lock_path).pid == os.getpid()


def test_counters_are_persisted_and_never_repeat(tmp_path):
    with Workspace.open(tmp_path) as workspace:
        assert [workspace.next_id("project") for _ in range(3)] == [1, 2, 3]
        assert workspace.next_id("other") == 1
    with Workspace.open(tmp_path) as workspace:
        assert workspace.next_id("project") == 4
    created = json.loads((tmp_path / "workspace.json").read_text(encoding="utf-8"))["created"]
    assert created


def test_counter_is_safe_between_threads(tmp_path):
    with Workspace.open(tmp_path) as workspace:
        numbers: list[int] = []

        def take():
            numbers.extend(workspace.next_id("p") for _ in range(10))

        threads = [threading.Thread(target=take) for _ in range(5)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sorted(numbers) == list(range(1, 51))


def test_damaged_workspace_file_surfaces_and_frees_the_lock(tmp_path):
    (tmp_path / "workspace.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(DamagedFile):
        Workspace.open(tmp_path)
    assert not (tmp_path / "workspace.lock").exists()


def test_newer_workspace_file_is_refused(tmp_path):
    (tmp_path / "workspace.json").write_text('{"format_version": 99}', encoding="utf-8")
    with pytest.raises(UnsupportedFormatVersion):
        Workspace.open(tmp_path)


def test_is_alive_when_the_process_exists_with_the_same_start():
    assert ws.is_alive(ws.current_lock_info())


def test_the_key_of_a_workspace_tells_folders_apart_and_hides_the_path(tmp_path):
    key = workspace_key(tmp_path / "home")
    assert key == workspace_key(tmp_path / "x" / ".." / "home")
    assert key != workspace_key(tmp_path / "other")
    assert "home" not in key and len(key) == 16
