"""The most useful order never depends on the images kept to measure, and never gives them a reason.

The order a learning keeps (``useful_order``) leaves the images kept to measure out before ranking: they
are neither candidates nor examples. So whatever their embeddings, levels and margins are, the order of every
other image is the same, and the list puts them last in import order without a reason, so their place says
nothing about their suggestion. The order of the anomaly type (``anomaly_learn.order_of``) follows the same
rule: its candidates are the images nobody labelled but those kept to measure.
"""

from dataclasses import replace

import numpy as np

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.anomaly.anomaly import Levels, Threshold
from continuous_learning.ml.anomaly.scores import order_of
from continuous_learning.ml.core.review_counts import held_back
from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.learning.learn_answers import useful_order
from continuous_learning.web.api.images.images_views import reason_out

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


def anomaly_order_with(held_seed):
    """Order 20 anomaly candidates; the vectors of 6 images kept to measure come from ``held_seed``."""
    ids = [f"a{index:02d}" for index in range(20)]
    held = [f"k{index}" for index in range(6)]
    found = vectors(26, 7)
    found[20:] = vectors(6, held_seed)
    by_id = dict(zip(ids + held, found, strict=True))
    entries = {image_id: LabelEntry(image_id, 0, None, None, reference="n") for image_id in held}
    candidates = [image_id for image_id in ids + held if not held_back(entries.get(image_id))]
    scores = {image_id: float(index) / 25 for index, image_id in enumerate(ids + held)}
    levels = Levels(Threshold(0.4, 0.2, 10), 0.8, 0.1, {}, {}, None, None)
    guesses = {image_id: {"level": "uncertain"} for image_id in candidates}
    order = order_of(candidates, scores, guesses, levels, by_id, (ids[:5], []), {}, 1)
    return order, held


def test_the_anomaly_order_never_holds_or_depends_on_the_images_kept_to_measure():
    first, held = anomaly_order_with(8)
    second, _ = anomaly_order_with(9)
    assert first == second
    assert not set(held) & {image_id for image_id, _ in first}
