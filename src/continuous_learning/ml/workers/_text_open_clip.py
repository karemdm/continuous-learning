"""The text tower of an OpenCLIP checkpoint (SigLIP 2, Perception Encoder Core), for the text worker.

The network is built from its OpenCLIP architecture name and the checkpoint the server downloaded and checked
(``_openclip.read_state``); the image tower is dropped once its last projection was read. Nothing is
downloaded here:

- **Tokenizer.** A network whose tokenizer is a Hugging Face file (SigLIP 2: ``tokenizer.json``) reads that
  file with ``transformers`` and cleans the text like OpenCLIP does (``canonicalize``: no punctuation, lower
  case, single spaces), then cuts at the context length (keeping the end token) and pads with the pad token.
  The others use the CLIP tokenizer OpenCLIP ships (``open_clip.get_tokenizer``, no file).
- **Image projection.** The image embeddings of Perception Encoder are stored before the last linear layer of
  the image tower (``timm`` ``num_classes=0``); its bias is zero in the checkpoints, so projecting a stored,
  normalised vector and normalising again gives the joint image-text vector exactly. ``image_head`` returns
  that weight; SigLIP 2 stores the joint vector already and returns None.
"""

from pathlib import Path
from typing import Any

import _openclip
import numpy as np
import open_clip
import torch
from open_clip.tokenizer import get_clean_fn
from transformers import PreTrainedTokenizerFast

CLEAN = "canonicalize"
PAD_TOKEN = "<pad>"


class HubTokenizer:
    """The tokenizer of a ``tokenizer.json`` file, padded and cut like OpenCLIP does.

    Args:
        path: the ``tokenizer.json`` file.
        context: the tokens per text.
    """

    def __init__(self, path: Path, context: int) -> None:
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(path))  # type: ignore[no-untyped-call,unused-ignore]
        self.context = context
        self.clean = get_clean_fn(CLEAN)
        pad = self.tokenizer.convert_tokens_to_ids(PAD_TOKEN)
        self.pad = int(pad) if isinstance(pad, int) else 0

    def __call__(self, texts: list[str]) -> Any:
        """Tokenize texts.

        Args:
            texts: the texts.

        Returns:
            int64 ``(N, context)``.
        """
        rows = self.tokenizer([self.clean(text) for text in texts], max_length=self.context, truncation=True)
        ids = np.full((len(texts), self.context), self.pad, dtype=np.int64)
        for number, row in enumerate(rows["input_ids"]):
            ids[number, : len(row)] = row
        return torch.from_numpy(ids)


def build(architecture: str, weights: Path | None) -> Any:
    """Build an OpenCLIP network from its checkpoint.

    Args:
        architecture: the OpenCLIP architecture name (``ViT-B-16-SigLIP2``).
        weights: the checkpoint, or None for random weights (tests).

    Returns:
        The network in evaluation mode.
    """
    model = open_clip.create_model(architecture, pretrained=None)
    if weights is not None:
        model.load_state_dict(_openclip.read_state(weights))
    return model.eval()


def image_head(model: Any) -> np.ndarray | None:
    """Read the last linear layer of the image tower, when the stored image embeddings come before it.

    Args:
        model: the OpenCLIP network.

    Returns:
        float32 ``(joint dim, stored dim)``, or None when the image tower ends without one.
    """
    head = getattr(getattr(model.visual, "trunk", None), "head", None)
    if not isinstance(head, torch.nn.Linear):
        return None
    return np.asarray(head.weight.detach().cpu().numpy(), dtype=np.float32)


def tokenizer(architecture: str, path: Path | None, context: int) -> Any:
    """Give the tokenizer of a network.

    Args:
        architecture: the OpenCLIP architecture name.
        path: the ``tokenizer.json`` file, or None for the CLIP tokenizer OpenCLIP ships.
        context: the tokens per text.

    Returns:
        A callable from texts to int64 ``(N, context)``.
    """
    if path is not None:
        return HubTokenizer(path, context)
    return open_clip.get_tokenizer(architecture, context_length=context)
