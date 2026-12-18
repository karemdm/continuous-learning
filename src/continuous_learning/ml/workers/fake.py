"""The fake family ``fake-memory``: embeddings from a hash of the bytes, no network and no torch.

It follows the family contract like a real family, so the runner, the queue, the device lanes and the
interface can be exercised before PyTorch is installed. The vector of an input is the SHA-256 of its bytes,
stretched to ``dim`` numbers in [-1, 1] and normalised: the same bytes always give the same vector.

``spec["test"]`` holds knobs that only the tests set (never the API): ``crash_at`` (exit without a final
line at that step), ``hang_at`` (stop writing at that step), ``slow_at`` (one step
of ``slow_seconds`` that writes nothing, then go on), ``garbage_at`` (write a line that is not JSON),
``ignore_cancel`` (never look at the cancel request) and ``spawn_child`` (start a sleeping child process, to
check that the whole process tree is stopped).
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SELF_CHECK_STEPS = 10
HANG_SECONDS = 3600.0
CHILD_SECONDS = 3600


def fake_vector(data: bytes, dim: int) -> np.ndarray:
    """Turn bytes into a deterministic unit vector.

    Args:
        data: the bytes (an image file, or a test input).
        dim: the length of the vector.

    Returns:
        A float32 vector of length ``dim`` with norm 1.
    """
    stream = b""
    counter = 0
    while len(stream) < dim:
        stream += hashlib.sha256(data + counter.to_bytes(4, "little")).digest()
        counter += 1
    values = np.frombuffer(stream[:dim], dtype=np.uint8).astype(np.float32) / 127.5 - 1.0
    norm = float(np.linalg.norm(values)) or 1.0
    return (values / norm).astype(np.float32)


class Family:
    """The worker of ``fake-memory``.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params = spec.get("params") or {}
        self.dim = int(params.get("dim", 16))
        self.delay = int(params.get("delay_ms", 0)) / 1000.0
        self.test: dict[str, Any] = spec.get("test") or {}
        self.out_dir = Path(str(spec.get("out_dir") or "."))
        self.images: list[dict[str, str]] = list((spec.get("inputs") or {}).get("images") or [])

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on tiny inputs: shape, norm and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, dim, steps, checks}``; ``steps`` is how many steps ran (fewer when cancelled).
        """
        if self.test.get("spawn_child"):
            child = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({CHILD_SECONDS})"])
            session.log(f"child {child.pid}")
        checks: list[str] = []
        steps = 0
        for step in range(SELF_CHECK_STEPS):
            if not self.test.get("ignore_cancel") and session.cancelled():
                break
            self._test_knobs(step)
            first = fake_vector(f"input-{step}".encode(), self.dim)
            again = fake_vector(f"input-{step}".encode(), self.dim)
            if (
                first.shape != (self.dim,)
                or not np.allclose(first, again)
                or abs(np.linalg.norm(first) - 1) > 1e-4
            ):
                raise ValueError(f"fake vector failed its check at step {step}")
            steps = step + 1
            session.progress("self_check", steps, SELF_CHECK_STEPS)
            if self.delay:
                time.sleep(self.delay)
        if steps == SELF_CHECK_STEPS:
            checks = ["shape", "norm", "determinism"]
        return {"ok": steps == SELF_CHECK_STEPS, "dim": self.dim, "steps": steps, "checks": checks}

    def embed(self, session: Any) -> dict[str, Any]:
        """Embed the files listed in ``spec["inputs"]["images"]`` (``[{id, path}]``) into one segment.

        Args:
            session: the protocol session.

        Returns:
            ``{embedded, skipped}``; unreadable files are skipped with a ``bad_image`` warning.
        """
        images = self.images
        vectors: list[np.ndarray] = []
        ids: list[str] = []
        skipped: list[str] = []
        for number, image in enumerate(images):
            if session.cancelled():
                break
            self._test_knobs(number)
            try:
                data = Path(image["path"]).read_bytes()
            except OSError:
                skipped.append(image["id"])
                session.warning("bad_image", f"cannot read {image['id']}", {"image": image["id"]})
                continue
            vectors.append(fake_vector(data, self.dim))
            ids.append(image["id"])
            session.progress("embed", number + 1, len(images), "images")
        if vectors:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.out_dir / "seg-000000.npy", np.stack(vectors))
            (self.out_dir / "seg-000000.ids.json").write_text(json.dumps(ids), encoding="utf-8")
            session.segment("seg-000000.npy", "seg-000000.ids.json", len(ids))
        return {"embedded": len(ids), "skipped": skipped}

    def _test_knobs(self, step: int) -> None:
        """Misbehave at a step when a test asked for it.

        Args:
            step: the current step.
        """
        if self.test.get("crash_at") == step:
            sys.stderr.write("fake worker: crash requested, token hf_secretvalue123\n")
            sys.stderr.flush()
            os._exit(3)
        if self.test.get("garbage_at") == step:
            sys.stdout.write("this is not json\n")
            sys.stdout.flush()
        if self.test.get("slow_at") == step:
            time.sleep(float(self.test.get("slow_seconds", 1.0)))
        if self.test.get("hang_at") == step:
            time.sleep(HANG_SECONDS)
