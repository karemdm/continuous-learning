import json
import os
import sys
from pathlib import Path

import pytest

from continuous_learning.core.errors import FolderNotFound, WeightsConsentRequired
from continuous_learning.ml.bench import BENCH_FILE, BenchContext, PeakMemory, bench_images, record, run_bench
from continuous_learning.ml.components import Components
from continuous_learning.ml.devices import DeviceProbe
from continuous_learning.ml.runner import Limits

FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)


@pytest.fixture
def devices():
    return DeviceProbe(Path(sys.executable), [])


def test_bench_on_generated_images_measures_and_records(tmp_path, fake_components, devices):
    echoed = []
    result = run_bench(
        tmp_path, fake_components, devices, "fakenet-t", "cpu", 6, echo=echoed.append, limits=FAST
    )
    assert (result["component"], result["variant"], result["device"], result["n"]) == (
        "fakenet",
        "tiny",
        "cpu",
        6,
    )
    assert result["embedded"] == 6 and result["source"] == "generated"
    assert result["images_per_second"] > 0 and result["peak_ram_mb"] > 0
    assert echoed[0].startswith("fakenet Tiny on cpu") and echoed[-1] == "  6/6"
    saved = json.loads((tmp_path / BENCH_FILE).read_text(encoding="utf-8"))
    assert saved["results"]["fakenet:tiny:cpu"]["n"] == 6
    assert not (tmp_path / "runs" / "bench").exists()


def test_bench_on_a_folder_leaves_masks_out_and_keeps_other_results(
    tmp_path, fake_components, devices, dataset
):
    root = dataset.build(tmp_path / "data", {"Crack": 3, "Free": 3}, masks=True)
    record(tmp_path / "ws", "other:x:cpu", {"n": 1})
    result = run_bench(
        tmp_path / "ws", fake_components, devices, "fakenet", "cpu", 4, root, limits=FAST, echo=print
    )
    assert (result["source"], result["n"], result["embedded"]) == ("folder", 4, 4)
    images, source = bench_images(root, 100, tmp_path / "unused")
    assert source == "folder" and len(images) == 6 and all(item["path"].endswith(".jpg") for item in images)
    saved = json.loads((tmp_path / "ws" / BENCH_FILE).read_text(encoding="utf-8"))["results"]
    assert set(saved) == {"other:x:cpu", "fakenet:tiny:cpu"}


def test_bench_follows_the_consent_rule_and_needs_a_folder_that_exists(tmp_path, component_kit, devices):
    weights = {
        "file": "m.bin",
        "repo": "o/n",
        "revision": "a" * 40,
        "sha256": "b" * 64,
        "bytes": 5,
        "licence": "X",
    }
    heavy = Components((component_kit.write(tmp_path / "c", weights),))
    with pytest.raises(WeightsConsentRequired):
        run_bench(tmp_path / "ws", heavy, devices, "fakenet", "cpu", 2)
    with pytest.raises(FolderNotFound):
        bench_images(tmp_path / "missing", 2, tmp_path / "g")


def test_the_memory_sampler_reads_a_live_process_and_survives_a_dead_one():
    memory = PeakMemory()
    memory.start(os.getpid())
    assert memory.stop() > 0
    dead = PeakMemory()
    dead.start(2**31 - 1)
    assert dead.stop() == 0
    assert PeakMemory().stop() == 0


def test_the_context_prints_tenths_and_never_cancels():
    lines = []
    context = BenchContext(lines.append)
    for done in range(21):
        context.progress(done, 20)
    context.progress(0, 0)
    assert len(lines) == 11 and not context.cancelled()
