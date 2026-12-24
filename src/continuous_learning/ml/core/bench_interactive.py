"""``continuous-learning bench --family int-sam21``: how fast a click-to-segment family encodes and decodes.

The encoder runs on ``n`` images (its time per image is what the screen of click-to-segment announces while
an image is prepared); then ``CLICKS_PER_IMAGE`` random single clicks per image are decoded one by one on the
cached embeddings; when the images of the folder have masks next to them, the mean number of clicks to reach
IoU 0.9 is counted. The result is recorded in ``<workspace>/bench.json`` like the other measures
(``ml/core/bench.py``).
"""

import platform
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.core.errors_ml import ComponentNotFound
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.image_collect import collect
from continuous_learning.data.media.masks import find_pairs
from continuous_learning.data.media.thumbnails import read_image
from continuous_learning.ml.catalog.components import Components, check_installed
from continuous_learning.ml.catalog.weights import ensure_weights, require_consent
from continuous_learning.ml.core.bench import (
    BENCH_RUN,
    MIB,
    BenchContext,
    BenchMessages,
    Echo,
    PeakMemory,
    bench_images,
    record,
)
from continuous_learning.ml.core.bench_defaults import DEFAULT_FAMILY_N
from continuous_learning.ml.core.runner import Limits, Outcome, run_worker
from continuous_learning.ml.envs.devices import DeviceProbe, resolve_device
from continuous_learning.ml.segmentation.sam import DEFAULT_COMPONENT as SAM_COMPONENT
from continuous_learning.ml.segmentation.sam import SamChoice
from continuous_learning.ml.segmentation.sam import build_spec as sam_spec
from continuous_learning.ml.segmentation.sam import choose as sam_choose

INTERACTIVE_FAMILY = "int-sam21"
# the click-to-segment families and the segmenter component each one runs
INTERACTIVE_FAMILIES = {INTERACTIVE_FAMILY: SAM_COMPONENT, "int-mobilesam": "mobilesam", "int-samhq": "samhq"}
CLICKS_PER_IMAGE = 5  # random single clicks decoded per image to time the decoder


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
    """Read the size of an image as the encoder sees it (EXIF orientation applied), from its header.

    Args:
        path: the file.

    Returns:
        Its width and height in pixels, as shown.
    """
    info = read_image(Path(path))
    return info.width, info.height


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
