"""``continuous-learning bench``: how fast a backbone embeds, and how much memory it takes.

It runs the component's worker (the same ``embed`` operation as the jobs) on ``n`` images, either the first
``n`` images of a folder given on the command line (a real dataset, read only) or ``n`` generated noise images
written to the run folder. Measured:

- **images/s**: images embedded divided by the time of the embedding loop (decode, preprocess, network), as
  the worker reports it; loading the network is reported apart (``load_seconds``).
- **peak RAM**: the largest resident memory of the worker process and its children, sampled by the server
  every ``SAMPLE_SECONDS`` (psutil), so the figure covers the whole run, loading included.

The result is printed and recorded in ``<workspace>/bench.json`` under ``<component>:<variant>:<device>``; the
interface reads it for the speed of each size ("not measured" before). The vectors are not kept. The weights
follow the same consent rule as the jobs (``--download``).

**A detection family** (``--family det-matching-ntt``) is measured the same way on its ``predict`` operation:
the worker of the family, with the networks of its default variant for the device, finds the regions of every
image (SAM 2.1 automatic masks, DINOv2 tokens pooled per mask) without a region cache, against references with
one class and no exemplar, so nothing is suggested and matching costs nothing; images/s is the images
predicted divided by the time of the predict loop. It is recorded under ``<family>:<variant>:<device>``.

**Click-to-segment** (``--family int-sam21``, ``int-mobilesam`` or ``int-samhq``) is measured in
``ml/core/bench_interactive.py``.
"""

import json
import platform
import shutil
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from PIL import Image

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import FolderNotFound
from continuous_learning.core.job import UNIT_ITEMS
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.data.media.image_collect import collect
from continuous_learning.data.media.masks import find_pairs
from continuous_learning.ml.catalog.components import Components, check_installed
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import ensure_weights, require_consent, require_consent_all
from continuous_learning.ml.core.bench_defaults import DEFAULT_COMPONENT, DEFAULT_FAMILY_N, DEFAULT_N
from continuous_learning.ml.core.operation import operation_spec
from continuous_learning.ml.core.protocol import HELLO, SEGMENT, Message
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.detection.choice import choose, component_specs
from continuous_learning.ml.embeddings.embed import build_spec, choose_extractor
from continuous_learning.ml.envs.devices import DeviceProbe, resolve_device

FORMAT_VERSION = 1
BENCH_FILE = "bench.json"
BENCH_RUN = "bench"
BENCH_CLASS = "object"
REFERENCES = "references/references.json"
SAMPLE_SECONDS = 0.1
GENERATED_SIZE = (512, 384)
MIB = 1024 * 1024

Echo = Callable[[str], None]


class PeakMemory:
    """Samples the resident memory of a process tree on a thread and keeps the largest value."""

    def __init__(self) -> None:
        self.peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._root: psutil.Process | None = None

    def start(self, pid: int) -> None:
        """Start sampling a process (it is read once right away, before the thread runs).

        Args:
            pid: the root process.
        """
        try:
            self._root = psutil.Process(pid)
        except psutil.Error:
            return
        self._read()
        self._thread = threading.Thread(target=self._sample, name="bench-memory", daemon=True)
        self._thread.start()

    def stop(self) -> int:
        """Stop sampling (the process is read one last time when it is still alive).

        Returns:
            The peak resident memory in bytes (0 when nothing was sampled).
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._read()
        return self.peak

    def _read(self) -> bool:
        """Read the resident memory of the process tree once and keep the largest value.

        Returns:
            False when the process is gone.
        """
        if self._root is None:
            return False
        try:
            processes = [self._root, *self._root.children(recursive=True)]
            total = sum(process.memory_info().rss for process in processes)
        except psutil.Error:
            return False
        self.peak = max(self.peak, total)
        return True

    def _sample(self) -> None:
        """Sample until stopped or the process is gone."""
        while not self._stop.is_set() and self._read():
            self._stop.wait(SAMPLE_SECONDS)


@dataclass
class BenchContext:
    """The job context of a bench run: prints the progress, never cancelled.

    Attributes:
        echo: where the lines go.
        job_id: the id written in the spec.
    """

    echo: Echo
    job_id: str = BENCH_RUN
    _last: int = -1

    def progress(
        self, done: int, total: int, unit: str = UNIT_ITEMS, phase: str | None = None, kept: int = 0
    ) -> None:
        """Print the progress in tenths.

        Args:
            done: units done.
            total: units in all.
            unit: what the units count (not printed).
            phase: the step (not printed).
            kept: units an earlier attempt had done (not printed).
        """
        tenth = done * 10 // total if total else 10
        if tenth != self._last:
            self._last = tenth
            self.echo(f"  {done}/{total}")

    def cancelled(self) -> bool:
        """Tell whether to stop.

        Returns:
            Always False (stop the command with Ctrl+C).
        """
        return False


class BenchMessages:
    """Follows the worker lines: starts the memory sampler on ``hello`` and drops the segments.

    Args:
        memory: the sampler.
        folder: the run folder.
    """

    def __init__(self, memory: PeakMemory, folder: Path) -> None:
        self.memory = memory
        self.folder = folder

    def __call__(self, message: Message) -> None:
        """Act on one line.

        Args:
            message: the line.
        """
        if message.type == HELLO:
            self.memory.start(int(message.fields["pid"]))
        elif message.type == SEGMENT:
            (self.folder / str(message.fields["path"])).unlink(missing_ok=True)
            (self.folder / str(message.fields["ids_path"])).unlink(missing_ok=True)


def bench_images(folder: Path | None, count: int, target: Path) -> tuple[list[dict[str, str]], str]:
    """Choose the images of a bench run.

    Args:
        folder: a folder of images (walked recursively, sorted; segmentation masks next to the images are
            left out), or None to generate noise images.
        count: how many images.
        target: where generated images are written.

    Returns:
        ``[{id, path}]`` and the source (``folder`` or ``generated``).

    Raises:
        FolderNotFound: if the folder does not exist.
    """
    if folder is not None:
        if not folder.is_dir():
            raise FolderNotFound(str(folder))
        candidates = collect([folder]).candidates
        masks = find_pairs([(item.group, item.name) for item in candidates]).masks
        photos = [item for place, item in enumerate(candidates) if place not in masks]
        paths = sorted(str(item.path) for item in photos)[:count]
        return [{"id": f"b{number:06d}", "path": path} for number, path in enumerate(paths)], "folder"
    target.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(0)
    images = []
    for number in range(count):
        pixels = generator.integers(0, 256, (GENERATED_SIZE[1], GENERATED_SIZE[0], 3), dtype=np.uint8)
        path = target / f"g{number:06d}.jpg"
        Image.fromarray(pixels).save(path, "JPEG", quality=90)
        images.append({"id": f"b{number:06d}", "path": str(path)})
    return images, "generated"


def record(workspace_root: Path, key: str, result: JsonObject) -> None:
    """Keep a bench result in the workspace.

    Args:
        workspace_root: the workspace.
        key: ``<component>:<variant>:<device>``.
        result: the result.
    """
    path = workspace_root / BENCH_FILE
    data = read_json(path, FORMAT_VERSION) if path.exists() else {}
    found = data.get("results")
    results: dict[str, JsonObject] = dict(found) if isinstance(found, dict) else {}
    results[key] = result
    write_json(path, {"format_version": FORMAT_VERSION, "results": results})


def run_bench(
    workspace_root: Path,
    components: Components,
    devices: DeviceProbe,
    name: str = DEFAULT_COMPONENT,
    device: str = "auto",
    count: int = DEFAULT_N,
    folder: Path | None = None,
    consent: bool = False,
    echo: Echo = print,
    limits: Limits | None = None,
) -> JsonObject:
    """Measure a backbone and record the result.

    Args:
        workspace_root: the workspace (open: its lock is held by the caller).
        components: the component catalogue.
        devices: the device probe of the ML Python.
        name: ``dinov2-s``, ``dinov2-b``, ``dinov2`` (default variant of the device) or ``dinov2:vits14``.
        device: ``auto`` or a device id.
        count: how many images.
        folder: a folder of real images, or None to generate them.
        consent: whether the weights may be downloaded.
        echo: where the progress lines go.
        limits: the watchdog times; None uses the defaults.

    Returns:
        ``{component, variant, device, size, batch_size, n, embedded, source, images_per_second, seconds,
        load_seconds, peak_ram_mb, python, at}``.

    Raises:
        ComponentNotFound: if the name matches no component.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        ComponentNotInstalled: if a module is missing.
        WeightsConsentRequired: if the weights must be downloaded without ``consent``.
        FolderNotFound: if the folder does not exist.
    """
    component, variant = components.find(name)
    probe = devices.get()
    resolved = resolve_device(device, probe)
    check_installed(component, probe)
    extractor = choose_extractor(component, variant.id if variant else None, resolved)
    require_consent(workspace_root, component, extractor.variant, consent)
    run_folder = workspace_root / "runs" / BENCH_RUN
    shutil.rmtree(run_folder, ignore_errors=True)
    context = BenchContext(echo)
    echo(f"{component.id} {extractor.variant.label} on {resolved}")
    weights = ensure_weights(
        workspace_root, component, extractor.variant, consent, context.progress, context.cancelled
    )
    images, source = bench_images(folder, count, run_folder / "images")
    spec = build_spec(BENCH_RUN, extractor, resolved, weights, images)
    memory = PeakMemory()
    try:
        outcome = run_worker(
            devices.python, spec, run_folder, context, limits, BenchMessages(memory, run_folder)
        )
    finally:
        peak = memory.stop()
    shutil.rmtree(run_folder, ignore_errors=True)
    worker = outcome.result
    result: JsonObject = {
        "component": component.id,
        "variant": extractor.variant.id,
        "device": resolved,
        "size": extractor.size,
        "batch_size": spec["params"]["batch_size"],
        "n": len(images),
        "embedded": int(worker.get("embedded", 0)),
        "source": source,
        "images_per_second": float(worker.get("images_per_second", 0.0)),
        "seconds": float(worker.get("seconds", 0.0)),
        "load_seconds": float(worker.get("load_seconds", 0.0)),
        "peak_ram_mb": round(peak / MIB),
        "python": str(outcome.hello.get("python", "")),
        "machine": platform.machine(),
        "at": utc_now(),
    }
    record(workspace_root, f"{component.id}:{extractor.variant.id}:{resolved}", result)
    return result


def bench_references(folder: Path) -> Path:
    """Write the references of a family bench run: one class and no exemplar, so no region scores.

    Args:
        folder: the run folder.

    Returns:
        The ``references.json`` the ``predict`` operation reads (its vectors are in ``references.npz``).
    """
    target = folder / REFERENCES
    target.parent.mkdir(parents=True, exist_ok=True)
    empty = np.zeros((0, 0), dtype=np.float32)
    np.savez(target.with_suffix(".npz"), vectors=empty, labels=np.zeros(0, dtype=np.int64), negatives=empty)
    target.write_text(json.dumps({"classes": [BENCH_CLASS]}), encoding="utf-8")
    return target


def run_family_bench(
    workspace_root: Path,
    families: Families,
    components: Components,
    devices: DeviceProbe,
    family_id: str,
    device: str = "auto",
    count: int = DEFAULT_FAMILY_N,
    folder: Path | None = None,
    consent: bool = False,
    echo: Echo = print,
    limits: Limits | None = None,
    test: Mapping[str, Any] | None = None,
) -> JsonObject:
    """Measure the ``predict`` operation of a detection family and record the result.

    Args:
        workspace_root: the workspace (open: its lock is held by the caller).
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe of the ML Python.
        family_id: the family (``det-matching-ntt``); its default variant for the device is measured.
        device: ``auto`` or a device id.
        count: how many images.
        folder: a folder of real images, or None to generate them.
        consent: whether the weights may be downloaded.
        echo: where the progress lines go.
        limits: the watchdog times; None uses the defaults.
        test: the ``test`` block of the spec (tests only: ``{"fake": true}`` swaps the networks).

    Returns:
        ``{family, variant, device, n, predicted, source, images_per_second, seconds, peak_ram_mb, python,
        machine, at}``.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotTrainable: if it is not a detection family that runs in a worker.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        FamilyNotInstalled: if a module is missing.
        WeightsConsentRequired: if the weights must be downloaded without ``consent``.
        FolderNotFound: if the folder does not exist.
    """
    choice = choose(families, devices, family_id, None, device, {}, components)
    require_consent_all(workspace_root, choice.parts, consent)
    variant = str(choice.variant["id"])
    run_folder = workspace_root / "runs" / BENCH_RUN
    shutil.rmtree(run_folder, ignore_errors=True)
    context = BenchContext(echo)
    echo(f"{choice.family.id} {variant} on {choice.device}")
    networks = component_specs(workspace_root, choice, consent, context)
    images, source = bench_images(folder, count, run_folder / "images")
    inputs: JsonObject = {
        "classes": [BENCH_CLASS],
        "weights": str(bench_references(run_folder)),
        "predict": images,
    }
    spec = operation_spec(BENCH_RUN, choice, choice.device, "predict", networks, inputs)
    if test:
        spec["test"] = dict(test)
    memory = PeakMemory()
    try:
        outcome = run_worker(
            devices.python, spec, run_folder, context, limits, BenchMessages(memory, run_folder)
        )
    finally:
        peak = memory.stop()
    shutil.rmtree(run_folder, ignore_errors=True)
    worker = outcome.result
    predicted = int(worker.get("predicted", 0))
    seconds = float(worker.get("predict_seconds", 0.0))
    result: JsonObject = {
        "family": choice.family.id,
        "variant": variant,
        "device": choice.device,
        "n": len(images),
        "predicted": predicted,
        "source": source,
        "images_per_second": round(predicted / seconds, 3) if seconds > 0 and predicted else 0.0,
        "seconds": seconds,
        "peak_ram_mb": round(peak / MIB),
        "python": str(outcome.hello.get("python", "")),
        "machine": platform.machine(),
        "at": utc_now(),
    }
    record(workspace_root, f"{choice.family.id}:{variant}:{choice.device}", result)
    return result


def measured(workspace_root: Path, key: str) -> JsonObject | None:
    """Read a bench result kept in the workspace.

    Args:
        workspace_root: the workspace.
        key: ``<component or family>:<variant>:<device>``.

    Returns:
        The result, or None when it was never measured (or the file cannot be read).
    """
    path = workspace_root / BENCH_FILE
    try:
        data = read_json(path, FORMAT_VERSION) if path.exists() else {}
    except (OSError, ValueError, AppError):
        return None
    found = data.get("results")
    result = found.get(key) if isinstance(found, dict) else None
    return dict(result) if isinstance(result, dict) else None
