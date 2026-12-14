"""The image search by text: the backbones that can do it for a project, and the images ranked for a text.

The ranking reuses the image embeddings the embed job stored for the backbone (``ml/embeddings``): the active
images of the project that have a vector are ordered by the cosine between their vector and the vector of the
text (``text_cache.py``), highest first. For Perception Encoder the stored vectors are projected first by the
last layer of its image tower and normalised again (``ml/workers/_text_open_clip.py`` says why this is exact).
Nothing is computed here: when images lack an embedding or the text was never encoded, the answer says
``ready: false`` with the ``reason``, and ``text_job.py`` does that work in the queue.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.weights import missing_weights
from continuous_learning.ml.embeddings.embed import Extractor, choose_extractor
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.search.text_cache import clean_query, read_head, read_text_vector
from continuous_learning.ml.search.towers import TextTower, find_tower, text_parts

DEFAULT_LIMIT = 200
NO_IMAGES, NOT_EMBEDDED, NOT_ENCODED = "no_images", "not_embedded", "text_not_encoded"


@dataclass(frozen=True)
class Backbone:
    """A backbone chosen for a search: its extractor and its text tower.

    Attributes:
        extractor: the image extractor (default size, plain views).
        tower: the text tower of the same variant.
    """

    extractor: Extractor
    tower: TextTower


def choose_backbone(
    components: Components,
    towers: tuple[TextTower, ...],
    component_id: str,
    variant_id: str | None,
    device: str,
) -> Backbone:
    """Choose the extractor and the text tower of a search.

    Args:
        components: the catalogue.
        towers: the text towers.
        component_id: the component.
        variant_id: the variant, or None for the default of the device.
        device: the device id.

    Returns:
        The backbone.

    Raises:
        ComponentNotFound: if the component or the variant does not exist or cannot search by text.
    """
    extractor = choose_extractor(components.get(component_id), variant_id, device)
    return Backbone(extractor, find_tower(towers, component_id, extractor.variant.id))


def rank(vectors: np.ndarray, text: np.ndarray, head: np.ndarray | None) -> np.ndarray:
    """Score stored image vectors against a text vector.

    Args:
        vectors: float32 ``(n, stored dim)``, L2-normalised.
        text: float32 ``(dim,)``, L2-normalised.
        head: the image projection ``(dim, stored dim)``, or None when the stored vectors are already in the
            joint space.

    Returns:
        float32 ``(n,)``: the cosine of each image with the text.
    """
    if head is not None:
        vectors = vectors @ head.T
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-12)
    return np.asarray(vectors @ text, dtype=np.float32)


def coverage(images: Images, project_id: str, extractor: Extractor) -> tuple[int, int]:
    """Count the active images of a project and those with an embedding of an extractor.

    Args:
        images: the image store.
        project_id: the project.
        extractor: the extractor.

    Returns:
        ``(images, embedded)``.
    """
    ids = list(images.active(project_id))
    store = EmbeddingStore(images.projects.workspace.root, extractor.fingerprint)
    return len(ids), len(ids) - len(store.missing(ids))


def search_options(
    images: Images, components: Components, towers: tuple[TextTower, ...], project_id: str, device: str
) -> JsonObject:
    """List the backbones that can search the images of a project by text.

    Args:
        images: the image store.
        components: the catalogue.
        towers: the text towers.
        project_id: the project.
        device: the device id (it picks the default variant).

    Returns:
        ``default`` (the component with the most embedded images; the first on a tie) and ``options``: per
        component ``component``, ``variant``, ``name`` (pt/en), ``label``, ``images``, ``embedded`` and
        ``download_bytes`` (what a first search would download, 0 when everything is here).
    """
    root = images.projects.workspace.root
    options: list[JsonObject] = []
    for component_id in dict.fromkeys(tower.component for tower in towers):
        component = components.components.get(component_id)
        if component is None:
            continue
        backbone = choose_backbone(components, towers, component_id, None, device)
        total, embedded = coverage(images, project_id, backbone.extractor)
        parts = [(component, backbone.extractor.variant), *text_parts(components, backbone.tower)]
        missing = missing_weights(root, parts)
        options.append(
            {
                "component": component_id,
                "variant": backbone.extractor.variant.id,
                "name": dict(component.name),
                "label": backbone.extractor.variant.label,
                "images": total,
                "embedded": embedded,
                "download_bytes": sum(v.weights.bytes for _, v in missing if v.weights is not None),
            }
        )
    best = max(options, key=lambda option: option["embedded"], default=None)
    return {"default": None if best is None else best["component"], "options": options}


def search(
    images: Images, backbone: Backbone, project_id: str, query: str, limit: int = DEFAULT_LIMIT
) -> JsonObject:
    """Rank the images of a project for a text.

    Args:
        images: the image store.
        backbone: the extractor and text tower.
        project_id: the project.
        query: the text.
        limit: how many images to give, best first.

    Returns:
        ``ready``, ``reason`` (``no_images``, ``not_embedded`` or ``text_not_encoded`` when not ready), the
        ``component``, ``variant``, ``query`` (cleaned), ``images``, ``embedded``, ``count`` (images ranked)
        and ``results`` (``[{id, score}]``, best first, at most ``limit``).
    """
    root: Path = images.projects.workspace.root
    ids = list(images.active(project_id))
    store = EmbeddingStore(root, backbone.extractor.fingerprint)
    missing = len(store.missing(ids))
    answer: JsonObject = {
        "ready": False,
        "reason": None,
        "component": backbone.tower.component,
        "variant": backbone.tower.variant,
        "query": clean_query(query),
        "images": len(ids),
        "embedded": len(ids) - missing,
        "count": 0,
        "results": [],
    }
    text, head = read_text_vector(root, backbone.tower, query), read_head(root, backbone.tower)
    stored_dim = backbone.extractor.variant.dim
    if not ids:
        return {**answer, "reason": NO_IMAGES}
    if missing:
        return {**answer, "reason": NOT_EMBEDDED}
    if text is None or (head is None and text.shape[0] != stored_dim):
        return {**answer, "reason": NOT_ENCODED}
    found, vectors = store.load(ids)
    scores = rank(vectors, text, head)
    order = np.argsort(-scores, kind="stable")[:limit]
    results = [{"id": found[i], "score": round(float(scores[i]), 4)} for i in order]
    return {**answer, "ready": True, "count": len(found), "results": results}
