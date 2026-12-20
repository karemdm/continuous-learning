from continuous_learning.labeling.classes.records import ClassLabel
from continuous_learning.labeling.classes.review import ReviewCounts
from continuous_learning.labeling.classes.summaries import ReferenceSummary
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS
from continuous_learning.web.api.labels.labels_views import class_label_out, reference_out, review_out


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


def test_the_reference_set_gives_the_floor_of_the_measure():
    out = reference_out(ReferenceSummary(total=4, per_class={"c001": 4}, seen=0, paired=0, agree=0))
    assert out.floor == FLOOR_PER_CLASS
