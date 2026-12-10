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

**Click-to-segment** (``--family int-sam21``, ``int-mobilesam`` or ``int-samhq``): the encoder time
per image, the decoder time per click (random single clicks on the cached embeddings) and, when the images
of the folder have masks next to them, the mean number of clicks to reach IoU 0.9. The screen of
click-to-segment announces "about N s" for an image only once the encoder time was measured here.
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
from continuous_learning.core.errors_ml import ComponentNotFound
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.data.media.image_collect import collect
from continuous_learning.data.media.masks import find_pairs
from continuous_learning.ml.catalog.components import Components, check_installed
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import ensure_weights, require_consent, require_consent_all
from continuous_learning.ml.core.protocol import HELLO, SEGMENT, Message
from continuous_learning.ml.core.runner import Limits, Outcome, run_worker
from continuous_learning.ml.detection.choice import choose, component_specs
from continuous_learning.ml.detection.finetune_choice import worker_spec
from continuous_learning.ml.embeddings.embed import build_spec, choose_extractor
from continuous_learning.ml.envs.devices import DeviceProbe, resolve_device
from continuous_learning.ml.segmentation.sam import DEFAULT_COMPONENT as SAM_COMPONENT
from continuous_learning.ml.segmentation.sam import SamChoice
from continuous_learning.ml.segmentation.sam import build_spec as sam_spec
from continuous_learning.ml.segmentation.sam import choose as sam_choose

FORMAT_VERSION = 1
BENCH_FILE = "bench.json"
BENCH_RUN = "bench"
DEFAULT_N = 200
DEFAULT_COMPONENT = "dinov2-s"
DEFAULT_FAMILY_N = 20  # a detection family segments every image: fewer images by default
BENCH_CLASS = "object"
REFERENCES = "references/references.json"
SAMPLE_SECONDS = 0.1
GENERATED_SIZE = (512, 384)
MIB = 1024 * 1024
INTERACTIVE_FAMILY = "int-sam21"
# the click-to-segment families and the segmenter component each one runs
INTERACTIVE_FAMILIES = {INTERACTIVE_FAMILY: SAM_COMPONENT, "int-mobilesam": "mobilesam", "int-samhq": "samhq"}
CLICKS_PER_IMAGE = 5  # random single clicks decoded per image to time the decoder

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

    def progress(self, done: int, total: int, unit: str = "items", phase: str | None = None) -> None:
        """Print the progress in tenths.

        Args:
            done: units done.
            total: units in all.
            unit: what the units count (not printed).
            phase: the step (not printed).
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
    spec = worker_spec(
        BENCH_RUN, choice.family, variant, choice.device, "predict", choice.params, networks, inputs
    )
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


def bench_masks(folder: Path | None, images: list[dict[str, str]]) -> dict[str, str]:
    """Find the reference masks next to the images of a bench run (for the clicks to reach the IoU).

    Args:
        folder: the folder of the images, or None for generated ones.
        images: ``[{id, path}]`` of the run.

    Returns:
        For each image id that has one mask, the path of that mask.
    """
    if folder is None:
        return {}
    candidates = collect([folder]).candidates
    pairs = find_pairs([(item.group, item.name) for item in candidates]).of_image()
    by_path = {str(candidates[image].path): masks for image, masks in pairs.items() if len(masks) == 1}
    return {
        item["id"]: str(candidates[by_path[item["path"]][0]].path)
        for item in images
        if item["path"] in by_path
    }


def image_size(path: str) -> tuple[int, int]:
    """Read the size of an image.

    Args:
        path: the file.

    Returns:
        Its width and height in pixels.
    """
    with Image.open(path) as picture:
        return picture.size


def click_prompts(count: int, seed: int = 0) -> list[list[float]]:
    """Place the random clicks of the decoder measure, in relative coordinates.

    Args:
        count: how many clicks.
        seed: the seed.

    Returns:
        ``[[x, y]]`` between 0.1 and 0.9.
    """
    generator = np.random.default_rng(seed)
    return [[float(x), float(y)] for x, y in generator.uniform(0.1, 0.9, (count, 2))]


@dataclass
class SamSteps:
    """The worker calls of a click-to-segment bench: each step in its own run folder, one peak of memory.

    Attributes:
        python: the ML Python.
        base: the spec of the family without images (``op`` and ``inputs`` are added per step).
        folder: the run folder of the bench.
        context: the job context.
        limits: the watchdog times; None uses the defaults.
        memory: the peak memory of the whole bench.
    """

    python: Path
    base: JsonObject
    folder: Path
    context: BenchContext
    limits: Limits | None
    memory: PeakMemory

    def run(self, step: str, spec: JsonObject) -> Outcome:
        """Run one worker operation in ``folder/step``.

        Args:
            step: the name of the step (its run folder).
            spec: the spec of the operation.

        Returns:
            How the worker ended.
        """
        messages = BenchMessages(self.memory, self.folder)
        return run_worker(self.python, spec, self.folder / step, self.context, self.limits, messages)

    def op(self, step: str, items: list[JsonObject]) -> Outcome | None:
        """Run the operation ``step`` of the family on items, when there are any.

        Args:
            step: the operation (``decode`` or ``clicks``), also the name of its run folder.
            items: the ``inputs.items`` of the operation.

        Returns:
            How the worker ended, or None without items.
        """
        if not items:
            return None
        return self.run(step, {**self.base, "op": step, "inputs": {"items": items}})


def click_items(done: list[dict[str, str]], out_dir: Path) -> list[JsonObject]:
    """Give the random single clicks to decode on the encoded images, ``CLICKS_PER_IMAGE`` each.

    Args:
        done: the encoded images, ``{id, path, out}`` (``out`` is the embedding).
        out_dir: where the decoder writes its masks.

    Returns:
        ``[{embedding, out_dir, prompt}]``, the clicks in pixels of the image.
    """
    items: list[JsonObject] = []
    for item in done:
        width, height = image_size(item["path"])
        for x, y in click_prompts(CLICKS_PER_IMAGE):
            prompt = {"points": [[x * width, y * height, 1]]}
            items.append({"embedding": item["out"], "out_dir": str(out_dir), "prompt": prompt})
    return items


def mask_pairs(folder: Path | None, done: list[dict[str, str]]) -> list[JsonObject]:
    """Pair the encoded images that have a reference mask with it, for the clicks to IoU 0.9.

    Args:
        folder: the folder of real images, or None (generated images have no masks).
        done: the encoded images, ``{id, path, out}``.

    Returns:
        ``[{embedding, mask}]``, empty without reference masks.
    """
    masks = bench_masks(folder, done)
    return [{"embedding": item["out"], "mask": masks[item["id"]]} for item in done if item["id"] in masks]


def click_measures(
    encoded: Outcome, decoded: Outcome | None, clicked: Outcome | None, clicks: int
) -> JsonObject:
    """Give the times and the click counts of a click-to-segment bench from its worker results.

    Args:
        encoded: the encoder step.
        decoded: the decoder step, None without clicks.
        clicked: the clicks-to-IoU step, None without reference masks.
        clicks: how many clicks were decoded.

    Returns:
        ``{encoded, encode_seconds, decode_seconds, clicks, clicks_to_90, reached_90, python}``.
    """
    count = int(encoded.result.get("encoded", 0))
    encode_seconds = float(encoded.result.get("seconds", 0.0))
    decode_seconds = float(decoded.result.get("seconds", 0.0)) if decoded else 0.0
    counts = [item.get("clicks") for item in clicked.result.get("items", [])] if clicked else []
    reached = [int(found) for found in counts if isinstance(found, int)]
    return {
        "encoded": count,
        "encode_seconds": round(encode_seconds / count, 3) if count else None,
        "decode_seconds": round(decode_seconds / clicks, 4) if clicks and decode_seconds else None,
        "clicks": clicks,
        "clicks_to_90": round(sum(reached) / len(reached), 2) if reached else None,
        "reached_90": f"{len(reached)}/{len(counts)}" if counts else None,
        "python": str(encoded.hello.get("python", "")),
    }


def interactive_choice(
    workspace_root: Path, components: Components, devices: DeviceProbe, asked: tuple[str, str], consent: bool
) -> tuple[SamChoice, str]:
    """Pick the variant of a click-to-segment family for the device, checking it can run.

    Args:
        workspace_root: the workspace.
        components: the component catalogue.
        devices: the device probe of the ML Python.
        asked: the family (a key of ``INTERACTIVE_FAMILIES``) and ``auto`` or a device id.
        consent: whether the weights may be downloaded.

    Returns:
        ``(choice, device)``: the component, variant and precision, and the resolved device.

    Raises:
        ComponentNotFound: if the family is not a click-to-segment family.
    """
    family, device = asked
    if family not in INTERACTIVE_FAMILIES:
        raise ComponentNotFound(family)
    component = components.get(INTERACTIVE_FAMILIES[family])
    probe = devices.get()
    resolved = resolve_device(device, probe)
    check_installed(component, probe)
    choice = sam_choose(component, None, resolved)
    require_consent(workspace_root, component, choice.variant, consent)
    return choice, resolved


def run_interactive_bench(
    workspace_root: Path,
    components: Components,
    devices: DeviceProbe,
    device: str = "auto",
    count: int = DEFAULT_FAMILY_N,
    folder: Path | None = None,
    consent: bool = False,
    echo: Echo = print,
    limits: Limits | None = None,
    test: Mapping[str, Any] | None = None,
    family: str = INTERACTIVE_FAMILY,
) -> JsonObject:
    """Measure click-to-segment (a click-to-segment family): encoder, decoder, clicks to IoU 0.9.

    The encoder runs on the images (its time per image is what the screen announces while an image is
    prepared); then ``CLICKS_PER_IMAGE`` random clicks per image are decoded one by one; when the images have
    reference masks next to them, the clicks to reach IoU 0.9 are counted (``workers/_sam_clicks.py``).

    Args:
        workspace_root: the workspace (open: its lock is held by the caller).
        components: the component catalogue.
        devices: the device probe of the ML Python.
        device: ``auto`` or a device id.
        count: how many images.
        folder: a folder of real images (with masks or not), or None to generate them.
        consent: whether the weights may be downloaded.
        echo: where the progress lines go.
        limits: the watchdog times; None uses the defaults.
        test: the ``test`` block of the spec (tests only: ``{"fake": true}`` swaps the network).
        family: the click-to-segment family (a key of ``INTERACTIVE_FAMILIES``).

    Returns:
        ``{family, variant, device, n, encoded, source, encode_seconds, decode_seconds, clicks, clicks_to_90,
        reached_90, peak_ram_mb, python, machine, at}``; the click fields are None without reference masks.

    Raises:
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        ComponentNotInstalled: if a module is missing.
        WeightsConsentRequired: if the weights must be downloaded without ``consent``.
        FolderNotFound: if the folder does not exist.
        ComponentNotFound: if ``family`` is not a click-to-segment family.
    """
    choice, resolved = interactive_choice(workspace_root, components, devices, (family, device), consent)
    run_folder = workspace_root / "runs" / BENCH_RUN
    shutil.rmtree(run_folder, ignore_errors=True)
    context = BenchContext(echo)
    echo(f"{family} {choice.variant.label} on {resolved}")
    weights = ensure_weights(
        workspace_root, choice.component, choice.variant, consent, context.progress, context.cancelled
    )
    images, source = bench_images(folder, count, run_folder / "images")
    todo = [{**item, "out": str(run_folder / "embeddings" / f"{item['id']}.npz")} for item in images]
    base = sam_spec(BENCH_RUN, choice, resolved, weights, [], test)
    steps = SamSteps(devices.python, base, run_folder, context, limits, PeakMemory())
    try:
        encoded = steps.run("encode", sam_spec(BENCH_RUN, choice, resolved, weights, todo, test))
        done = [item for item in todo if Path(item["out"]).is_file()]
        items = click_items(done, run_folder / "masks")
        decoded = steps.op("decode", items)
        clicked = steps.op("clicks", mask_pairs(folder, done))
    finally:
        peak = steps.memory.stop()
    shutil.rmtree(run_folder, ignore_errors=True)
    result: JsonObject = {
        "family": family,
        "variant": choice.variant.id,
        "device": resolved,
        "n": len(images),
        "source": source,
        **click_measures(encoded, decoded, clicked, len(items)),
        "peak_ram_mb": round(peak / MIB),
        "machine": platform.machine(),
        "at": utc_now(),
    }
    record(workspace_root, f"{family}:{choice.variant.id}:{resolved}", result)
    return result
