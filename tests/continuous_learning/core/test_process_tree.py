import subprocess
import sys
import time

import psutil

from continuous_learning.core.process_tree import kill_tree


def test_kill_tree_ignores_a_process_that_is_gone():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    kill_tree(process.pid, timeout=0.1)


CHILD = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
    "print(child.pid, flush=True)\n"
    "time.sleep(60)\n"
)


def test_kill_tree_stops_the_process_and_the_one_it_started():
    parent = subprocess.Popen([sys.executable, "-c", CHILD], stdout=subprocess.PIPE, text=True)
    try:
        child_pid = int((parent.stdout.readline() or "0").strip())
        assert psutil.pid_exists(child_pid)
        kill_tree(parent.pid, timeout=10)
        parent.wait(10)
        deadline = time.monotonic() + 10
        while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not psutil.pid_exists(child_pid) or psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE
    finally:
        parent.kill()
        parent.stdout.close()
