from types import SimpleNamespace

from continuous_learning.data.export.export_manifest import objects_key


def plan_of(annotation_type):
    return SimpleNamespace(options=SimpleNamespace(annotation_type=annotation_type, format=""))


def test_an_export_counts_boxes_for_detection_and_shapes_for_segmentation():
    assert objects_key(plan_of("detection")) == "boxes"
    assert objects_key(plan_of("segmentation")) == "shapes"
