import numpy as np
import pytest

from continuous_learning.core.errors_ml import WorkerProtocol
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.embeddings.ranking import UNSURE
from continuous_learning.ml.segmentation.region_order import region_order, uncertainty


def write_probs(folder, image_id, value, classes=("a", "b")):
    folder.mkdir(parents=True, exist_ok=True)
    probs = np.full((len(classes), 4, 4), 0.0, dtype=np.float16)
    probs[0] = value
    np.savez(folder / f"{image_id}.npz", classes=np.array(classes, dtype="U32"), probs=probs)


def test_uncertainty_is_one_at_the_threshold_and_zero_when_sure():
    assert uncertainty(np.full((2, 3, 3), 0.5)) == 1.0
    assert uncertainty(np.stack([np.ones((3, 3)), np.zeros((3, 3))])) == 0.0
    assert uncertainty(np.zeros((1, 0, 0))) == 0.0


def test_the_order_puts_the_most_uncertain_first_and_leaves_out_the_images_kept_to_measure(tmp_path):
    for image_id, value in (("sure", 0.98), ("doubt", 0.5), ("some", 0.7), ("kept", 0.5), ("twin", 0.5)):
        write_probs(tmp_path, image_id, value)
    entries = {
        "kept": LabelEntry("kept", 0, None, None, reference="r"),
        "sure": LabelEntry("sure", 0, None, None),
    }
    order = region_order(
        tmp_path,
        ["sure", "doubt", "some", "kept", "twin", "missing"],
        ["a", "b"],
        entries,
        {"twin": "g", "doubt": "g"},
    )
    assert order == [("doubt", UNSURE), ("some", UNSURE), ("sure", UNSURE), ("twin", UNSURE)]


def test_a_broken_region_file_stops_the_order(tmp_path):
    write_probs(tmp_path, "bad", 2.0)
    with pytest.raises(WorkerProtocol):
        region_order(tmp_path, ["bad"], ["a", "b"], {}, {})
