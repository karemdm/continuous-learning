from continuous_learning.labeling.classes.records import ClassLabel
from continuous_learning.labeling.classes.review import ReviewCounts
from continuous_learning.web.api.labels.labels_views import class_label_out, review_out


def test_the_class_of_an_image_keeps_its_provenance():
    out = class_label_out(ClassLabel("c001", "human", "2026-12-08T10:00:00+00:00", "key"))
    assert out.class_id == "c001"
    assert out.source == "human"
    assert out.via == "key"


def test_the_review_says_when_its_version_no_longer_exists():
    counts = ReviewCounts(total=3, to_review=2)
    assert review_out(counts).orphaned is False
    out = review_out(counts, None, True)
    assert (out.to_review, out.model, out.orphaned) == (2, None, True)
