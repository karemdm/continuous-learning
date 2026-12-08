from continuous_learning.labeling.classes.records import ClassLabel
from continuous_learning.web.api.labels.labels_views import class_label_out


def test_the_class_of_an_image_keeps_its_provenance():
    out = class_label_out(ClassLabel("c001", "human", "2026-12-08T10:00:00+00:00", "key"))
    assert out.class_id == "c001"
    assert out.source == "human"
    assert out.via == "key"
