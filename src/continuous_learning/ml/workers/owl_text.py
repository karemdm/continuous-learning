"""The worker of the suggestions by text: OWLv2 finds the boxes of each class from a text, no training.

The server gives one text per class and the images to look at; the worker writes, for every image it could
read, the patches whose score for the text of a class reaches ``inputs.min_score`` (``suggest_text``):

1. **Texts.** Each text is tokenized with the CLIP tokenizer of OWLv2 (``component.vocab`` and
   ``component.merges``, downloaded by the server with the person's consent) and embedded once by the text
   tower (``_owl.OwlAdapter.text_queries``).
2. **Images.** OWLv2 runs once per image; the class head scores every patch against every text
   (``_owl.OwlAdapter.text_patches``). A patch takes the class of its best text and the score of that text,
   as the post-processing of OWLv2 does; the server applies NMS and the cap per image.

The boxes are relative ``x, y, w, h``; the file is ``boxes.jsonl`` in ``out_dir``, one line
``{image_id, boxes: [{bbox, class, score}]}`` per image, written as soon as the image is done; a job made
again after a stop keeps the lines an earlier attempt wrote for the same texts. An unreadable
image gives a ``bad_image`` warning and no line; the cancel is checked between images. The same inputs always
give the same boxes. ``spec["test"]["fake"]`` (tests only) swaps the network for ``_owl.FakeOwl``.
"""

import json
from pathlib import Path
from typing import Any

import _common
import _embedding
import _owl
import numpy as np

BOXES_FILE = "boxes.jsonl"
PHASE = "suggest_text"
READ_SIDE = 1024  # the shorter side an image is decoded at: OWLv2 sees it at 960 or 1008 pixels
DEFAULT_MIN_SCORE = 0.1


class Family:
    """The worker of the suggestions by text.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        inputs: dict[str, Any] = spec.get("inputs") or {}
        self.fake = bool((spec.get("test") or {}).get("fake"))
        self.owl: _owl.FakeOwl | _owl.OwlAdapter = _owl.FakeOwl(spec) if self.fake else _owl.OwlAdapter(spec)
        self.vocab = Path(str(component.get("vocab") or ""))
        self.merges = Path(str(component.get("merges") or ""))
        self.classes = [str(value) for value in inputs.get("classes") or []]
        self.texts = [str(value) for value in inputs.get("texts") or []]
        self.items = list(inputs.get("predict") or [])
        self.min_score = float(inputs.get("min_score", DEFAULT_MIN_SCORE))
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.stamp = _common.inputs_stamp(spec)  # the lines of an earlier attempt are kept only for it

    def queries(self) -> Any:
        """Embed the text of every class.

        Returns:
            The text vectors ``(N, D)`` in the form ``text_patches`` takes.
        """
        if isinstance(self.owl, _owl.FakeOwl):
            return self.owl.text_queries(self.texts)
        tokenizer = _owl.read_tokenizer(self.vocab, self.merges)
        return self.owl.text_queries(_owl.tokenize(tokenizer, self.texts))

    def boxes_of(self, rgb: np.ndarray, queries: Any) -> list[dict[str, Any]]:
        """Give the boxes of one image: each patch with the class of its best text, when it scores enough.

        Args:
            rgb: uint8 ``(H, W, 3)``.
            queries: the text vectors.

        Returns:
            ``[{bbox, class, score}]``, best first.
        """
        found = self.owl.text_patches(rgb, queries)
        best = np.argmax(found["scores"], axis=1)
        scores = found["scores"][np.arange(best.shape[0]), best]
        order = np.argsort(-scores, kind="stable")
        return [
            {
                "bbox": [round(float(value), 6) for value in found["boxes"][row]],
                "class": self.classes[int(best[row])],
                "score": round(float(scores[row]), 6),
            }
            for row in order
            if scores[row] >= self.min_score and found["boxes"][row][2] > 0 and found["boxes"][row][3] > 0
        ]

    def suggest_text(self, session: Any) -> dict[str, Any]:
        """Find the boxes of every image for the texts and write them into ``boxes.jsonl``.

        The lines an earlier attempt of the job wrote for the same texts are kept (``_common.kept_lines``):
        those images count as done and are not looked at again, and the model is not loaded when none is left.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, cancelled}``; ``predicted`` counts the lines an earlier attempt finished.
        """
        if len(self.texts) != len(self.classes) or not self.texts:
            raise ValueError("inputs.texts must give one text per class")
        path = self.out_dir / BOXES_FILE
        kept = _common.kept_lines(path, [str(item["id"]) for item in self.items], self.stamp)
        session.progress(PHASE, 0, len(self.items), "images", kept=len(kept))
        queries = None
        predicted, skipped, cancelled = 0, [], False
        with path.open("a", encoding="utf-8") as out:
            for number, item in enumerate(self.items, start=1):
                if session.cancelled():
                    cancelled = True
                    break
                if str(item["id"]) in kept:
                    predicted += 1
                    session.progress(PHASE, number, len(self.items), "images", kept=len(kept))
                    continue
                if queries is None:
                    self.owl.load()
                    queries = self.queries()
                try:
                    path_of = str(item["path"])
                    rgb = np.asarray(_embedding.shrink(_embedding.decode(path_of, READ_SIDE), READ_SIDE))
                except _embedding.UNREADABLE as error:
                    _common.warn_unreadable(session, item["id"], error)
                    skipped.append(str(item["id"]))
                    session.progress(PHASE, number, len(self.items), "images", kept=len(kept))
                    continue
                line = {"image_id": item["id"], "boxes": self.boxes_of(rgb, queries)}
                out.write(json.dumps(line) + "\n")
                out.flush()  # a stop keeps this image done
                predicted += 1
                session.progress(PHASE, number, len(self.items), "images", kept=len(kept))
        return {"predicted": predicted, "skipped": skipped, "cancelled": cancelled}
