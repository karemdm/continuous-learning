"""The most useful order never depends on the images kept to measure, and never gives them a reason.

The order a learning keeps (``learn.useful_order``) leaves the images kept to measure out before ranking: they
are neither candidates nor examples. So whatever their embeddings, levels and margins are, the order of every
other image is the same, and the list puts them last in import order without a reason, so their place says
nothing about their suggestion.
"""

from dataclasses import replace

import numpy as np

from continuous_learning.labeling.label_index import LabelEntry
from continuous_learning.ml.heads import fit
from continuous_learning.ml.learn import useful_order
from continuous_learning.web.api.images_api import reason_out

DIM = 16


def vectors(count, seed):
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((count, DIM)).astype(np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def order_with(held_rows, seed):
    """Order 40 images, the first ``len(held_rows)`` of which are kept to measure with vectors of ``seed``."""
    support = vectors(12, 1)
    model = fit(support, ["a", "b", "c"] * 4)
    targets = vectors(40, 2)
    targets[: len(held_rows)] = held_rows
    ids = [f"{index:016x}" for index in range(40)]
    held = LabelEntry(image_id="x", rev=0, class_id=None, source=None, reference="a")
    entries = {
        image_id: (replace(held, image_id=image_id) if row < len(held_rows) else None)
        for row, image_id in enumerate(ids)
    }
    order = useful_order(ids, targets, support, model.predict(targets), entries, {})
    return order, ids[: len(held_rows)], entries


def test_changing_the_held_images_changes_nothing_in_the_order():
    first, held, _ = order_with(vectors(8, 3), 3)
    second, _, _ = order_with(vectors(8, 4), 4)
    assert first == second
    assert not set(held) & {image_id for image_id, _ in first}


def test_a_held_image_never_gets_a_reason_even_if_a_file_names_one():
    _, held, entries = order_with(vectors(2, 5), 5)
    assert reason_out(held[0], entries[held[0]], {held[0]: "unsure"}) is None
    assert reason_out("other", None, {"other": "unsure"}) == "unsure"
    assert reason_out("other", None, None) is None
