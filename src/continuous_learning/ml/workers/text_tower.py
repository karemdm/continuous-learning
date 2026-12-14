"""The text worker: embed short texts with the text tower of an image-text backbone (``encode_text``).

The image search by text of Data and Label compares the vector of a text with the image embeddings the app
already stored for the same backbone. This worker computes the text side, in the ML Python, from the
checkpoint and the tokenizer the server downloaded and checked (it downloads nothing):

- ``loader: open_clip`` (SigLIP 2, Perception Encoder Core): ``_text_open_clip.py``. For Perception Encoder it
  also writes the last projection of the image tower, which the server applies to the stored image vectors.
- ``loader: tips`` (TIPS, TIPSv2): ``_tips_text.py`` with the SentencePiece model of TIPS (``_spm.py``).

The spec gives ``component`` (``loader``, ``model``, ``context``, ``weights``, ``tokenizer``),
``inputs.texts`` and the files to write: ``inputs.vectors`` (float32 ``(N, dim)``, L2-normalised) and
``inputs.head`` (the image projection, written only when there is one). ``spec["test"]["random_weights"]``
(tests only) builds the network with random weights and no checkpoint.
"""

import importlib
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

OPEN_CLIP = "open_clip"
TIPS = "tips"
PHASE = "encode_text"


def optional_path(value: Any) -> Path | None:
    """Turn a spec value into a path.

    Args:
        value: a path string, or None or empty.

    Returns:
        The path, or None.
    """
    return Path(str(value)) if value else None


class Family:
    """The text worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        inputs: dict[str, Any] = spec.get("inputs") or {}
        random = bool((spec.get("test") or {}).get("random_weights"))
        self.loader = str(component.get("loader", OPEN_CLIP))
        self.model_name = str(component["model"])
        self.context = int(component.get("context") or 64)
        self.weights = None if random else optional_path(component.get("weights"))
        self.tokenizer_file = optional_path(component.get("tokenizer"))
        self.texts = [str(text) for text in inputs.get("texts") or []]
        self.vectors = Path(str(inputs["vectors"]))
        self.head = Path(str(inputs["head"]))
        self.device = str(spec.get("device", "cpu"))
        self.threads = int(spec.get("threads") or 0)
        torch.manual_seed(int(spec.get("seed") or 0))

    def build(self) -> tuple[Any, Any, np.ndarray | None]:
        """Build the text tower, its tokenizer and the image projection.

        Returns:
            ``(encode, tokenize, head)``: ``encode`` takes token ids and gives the text vectors.
        """
        if self.loader == TIPS:
            tips = importlib.import_module("_tips_text")
            tower = tips.build_text_tower(self.model_name, self.weights).to(self.device)
            model = tips.load_tokenizer(self.tokenizer_file) if self.tokenizer_file else None
            return tower, lambda texts: tips.tokenize(model, texts), None
        clip = importlib.import_module("_text_open_clip")
        network = clip.build(self.model_name, self.weights)
        head = clip.image_head(network)
        network.visual = None  # only the text side is used from here on
        network = network.to(self.device)
        return network.encode_text, clip.tokenizer(self.model_name, self.tokenizer_file, self.context), head

    def encode_text(self, session: Any) -> dict[str, Any]:
        """Embed the texts and write the vectors (and the image projection when there is one).

        Args:
            session: the protocol session.

        Returns:
            ``{count, dim, head, load_seconds, seconds}``.
        """
        started = time.perf_counter()
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        session.progress(PHASE, 0, 1)
        encode, tokenize, head = self.build()
        loaded = time.perf_counter()
        with torch.no_grad():
            vectors = encode(tokenize(self.texts).to(self.device)).float()
            vectors = torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()
        np.save(self.vectors, np.asarray(vectors, dtype=np.float32), allow_pickle=False)
        if head is not None:
            np.save(self.head, head, allow_pickle=False)
        session.progress(PHASE, 1, 1)
        return {
            "count": len(self.texts),
            "dim": int(vectors.shape[1]),
            "head": head is not None,
            "load_seconds": round(loaded - started, 3),
            "seconds": round(time.perf_counter() - loaded, 3),
        }
