"""Following one object through the frames of a video with the SAM 2.1 video predictor (``propagate``).

``inputs.frames`` is ``[{id, path}]`` in the order the object is followed: the keyframe first, then the
frames after it (or before it, for a follow backward: the server sends them in that order, so the predictor
always walks forward). ``inputs.prompt`` is ``{mask: path}`` (a PNG of the keyframe's object, 0 or 255) or
``{box: [x0, y0, x1, y1]}`` in pixels of the frames. Every frame after the keyframe whose mask is not empty
is written to ``out_dir`` as ``<position>.png`` (0 or 255, the size of the frame); the first empty mask means
the object is lost and ends the follow. A cancel stops between two frames.

The frames are read one at a time when the predictor asks for them (``LazyFrames``) and resized as the
predictor of the ``sam2`` package resizes them, so the memory does not grow with the number of frames.
``torch`` and ``sam2`` are imported lazily; ``FakeFollower`` (tests only) gives the keyframe's mask on every
frame, up to ``spec["test"]["lost_at"]``.
"""

import importlib
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PHASE = "propagate"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
KEPT_FRAMES = 2  # frames the loader keeps in memory: the predictor reads the current one more than once
OBJECT = 1  # the id of the one object followed
MASK_VALUE = 255


def read_rgb(path: str) -> Image.Image:
    """Read a frame in RGB.

    Args:
        path: the image file.

    Returns:
        The image.
    """
    with Image.open(path) as image:
        return image.convert("RGB")


def read_mask(path: str) -> np.ndarray:
    """Read the mask of the keyframe's object.

    Args:
        path: a PNG, set where the object is.

    Returns:
        Booleans ``(H, W)``.
    """
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def write_mask(path: Path, mask: np.ndarray) -> None:
    """Write a mask as a PNG of 0 and 255, next to its name first so a crash leaves no half file.

    Args:
        path: the file.
        mask: booleans ``(H, W)``.
    """
    part = path.with_name(path.name + ".part")
    Image.fromarray(mask.astype(np.uint8) * MASK_VALUE).save(part, format="PNG")
    part.replace(path)


class LazyFrames:
    """The frames of a follow, read, resized and normalised only when the predictor asks for one.

    Args:
        torch: the ``torch`` module.
        paths: the frame files, in the order of the follow.
        size: the square side the predictor reads.
    """

    def __init__(self, torch: Any, paths: list[str], size: int) -> None:
        self.torch = torch
        self.paths = paths
        self.size = size
        self.mean = torch.tensor(MEAN, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(STD, dtype=torch.float32)[:, None, None]
        self.kept: dict[int, Any] = {}

    def __len__(self) -> int:
        """Count the frames.

        Returns:
            The number of frames.
        """
        return len(self.paths)

    def __getitem__(self, index: int) -> Any:
        """Give one frame as the predictor reads it.

        Args:
            index: its position in the follow.

        Returns:
            Float ``(3, size, size)``, normalised.
        """
        if index not in self.kept:
            image = read_rgb(self.paths[index]).resize((self.size, self.size), Image.Resampling.BILINEAR)
            pixels = self.torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
            while len(self.kept) >= KEPT_FRAMES:
                self.kept.pop(next(iter(self.kept)))
            self.kept[index] = (pixels - self.mean) / self.std
        return self.kept[index]


def loaded(frames: tuple[LazyFrames, int, int], **_options: Any) -> tuple[LazyFrames, int, int]:
    """Stand in for the frame loader of the predictor: give the lazy frames and their size.

    Args:
        frames: the frames, their height and their width.
        **_options: what the predictor passes its loader (not needed).

    Returns:
        ``frames`` as it is.
    """
    return frames


class Sam2Follower:
    """The SAM 2.1 video predictor of the ``sam2`` package.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        self.config = str(component["model"])
        self.weights = component.get("weights")
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.torch: Any = None
        self.predictor: Any = None

    def load(self) -> None:
        """Build the video predictor on the device.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        self.torch = importlib.import_module("torch")
        if self.device == "cpu" and self.threads > 0:
            self.torch.set_num_threads(self.threads)
        checkpoint: str | None = None
        if not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            checkpoint = str(self.weights)
        build = importlib.import_module("sam2.build_sam").build_sam2_video_predictor
        self.predictor = build(self.config, checkpoint, device=self.device)

    def follow(self, paths: list[str], prompt: dict[str, Any]) -> Any:
        """Follow the object of the first frame through the others.

        Args:
            paths: the frame files, the keyframe first.
            prompt: ``{mask: path}`` or ``{box: [x0, y0, x1, y1]}``.

        Yields:
            ``(position, mask)`` for each frame after the keyframe, in order.
        """
        torch = self.torch
        width, height = read_rgb(paths[0]).size
        frames = LazyFrames(torch, paths, int(self.predictor.image_size))
        module: Any = importlib.import_module("sam2.sam2_video_predictor")
        module.load_video_frames = partial(loaded, (frames, height, width))
        with torch.inference_mode():
            state = self.predictor.init_state(video_path="", offload_video_to_cpu=True)
            if "mask" in prompt:
                mask = torch.from_numpy(read_mask(str(prompt["mask"])))
                self.predictor.add_new_mask(state, frame_idx=0, obj_id=OBJECT, mask=mask)
            else:
                box = np.asarray(prompt["box"], dtype=np.float32)
                self.predictor.add_new_points_or_box(state, frame_idx=0, obj_id=OBJECT, box=box)
            for position, _objects, logits in self.predictor.propagate_in_video(state, start_frame_idx=0):
                if position > 0:
                    yield position, (logits[0, 0] > 0.0).cpu().numpy()


class FakeFollower:
    """A follower without a network (tests only): the keyframe's mask on every frame until ``lost_at``.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.lost_at = int((spec.get("test") or {}).get("lost_at") or 0)

    def load(self) -> None:
        """Do nothing: there are no weights."""

    def follow(self, paths: list[str], prompt: dict[str, Any]) -> Any:
        """Give the keyframe's mask (or its box filled) on the frames after it.

        Args:
            paths: the frame files, the keyframe first.
            prompt: ``{mask: path}`` or ``{box: [x0, y0, x1, y1]}``.

        Yields:
            ``(position, mask)`` for each frame after the keyframe; an empty mask from ``lost_at`` on.
        """
        width, height = read_rgb(paths[0]).size
        if "mask" in prompt:
            mask = read_mask(str(prompt["mask"]))
        else:
            x0, y0, x1, y1 = (int(round(value)) for value in prompt["box"])
            mask = np.zeros((height, width), dtype=bool)
            mask[y0:y1, x0:x1] = True
        for position in range(1, len(paths)):
            yield position, (mask & False) if self.lost_at and position >= self.lost_at else mask


def propagate(spec: dict[str, Any], session: Any) -> dict[str, Any]:
    """Follow the object of the keyframe and write its mask on each frame (see the module).

    Args:
        spec: the content of ``spec.json``.
        session: the protocol session.

    Returns:
        ``{frames: [{id, position, png}], total, lost, cancelled}``: the frames written, in order.
    """
    inputs: dict[str, Any] = spec.get("inputs") or {}
    frames: list[dict[str, str]] = list(inputs.get("frames") or [])
    fake = bool((spec.get("test") or {}).get("fake"))
    follower: Sam2Follower | FakeFollower = FakeFollower(spec) if fake else Sam2Follower(spec)
    follower.load()
    out_dir = Path(str(spec.get("out_dir") or "out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(frames) - 1
    written: list[dict[str, Any]] = []
    lost = cancelled = False
    session.progress(PHASE, 0, total)
    for position, mask in follower.follow(
        [item["path"] for item in frames], dict(inputs.get("prompt") or {})
    ):
        if session.cancelled():
            cancelled = True
            break
        if not mask.any():
            lost = True
            break
        path = out_dir / f"{position}.png"
        write_mask(path, mask)
        written.append({"id": frames[position]["id"], "position": position, "png": str(path)})
        session.progress(PHASE, position, total)
    return {"frames": written, "total": total, "lost": lost, "cancelled": cancelled}
