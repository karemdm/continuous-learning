from functools import partial
from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.projects.image_records import ImageRecord, VideoFrame
from continuous_learning.web.api.images.images_schemas import IDS_MAX
from continuous_learning.web.api.images.images_views import (
    ListSubset,
    difference_of,
    image_out,
    listing_scope,
    parse_ids,
)


def test_the_ids_filter_drops_blanks_and_repeats_and_keeps_the_order():
    assert parse_ids(None) is None
    assert parse_ids(" b, a ,,b,c ") == ["b", "a", "c"]


def test_the_ids_filter_refuses_too_many_ids():
    with pytest.raises(InvalidRequest):
        parse_ids(",".join(str(number) for number in range(IDS_MAX + 1)))


def test_a_job_needs_its_task():
    with pytest.raises(InvalidRequest):
        listing_scope(None, None, "p0001", "classification", None, 1, ListSubset())


def frame_record(key, number):
    origin = VideoFrame("vvvv", number, number / 2)
    return ImageRecord(key, f"{key}.jpg", (), ".jpg", "x", 1, 8, 8, "2026", "video:vvvv", video=origin)


def test_a_video_limits_the_list_to_its_frames_in_the_order_of_the_frames():
    photo = ImageRecord("photo", "photo.jpg", (), ".jpg", "x", 1, 8, 8, "2026", "photos")
    records = {"f2": frame_record("f2", 2), "photo": photo, "f0": frame_record("f0", 0)}
    labels = SimpleNamespace(images=SimpleNamespace(active=lambda _project: records))
    scope = partial(listing_scope, labels, None, "p0001", "classification", None, None)
    assert scope(ListSubset(video="vvvv")) == ("classification", ("f0", "f2"))
    assert scope(ListSubset(ids="f2,photo", video="vvvv"))[1] == ("f2",)
    assert scope(ListSubset(video="gone"))[1] == ()


def test_how_different_an_anomaly_answer_is_reads_the_score_of_its_side():
    assert difference_of({"class": "c002", "score": 0.7}, "c001") == 0.7
    assert difference_of({"class": "c001", "score": 0.7}, "c001") == pytest.approx(0.3)
    assert difference_of({"class": "c001"}, "c001") == -1.0  # an answer without a score goes last


def test_an_image_says_how_many_of_its_boxes_nobody_confirmed():
    entry = LabelEntry("f2", 1, None, None, objects=3, boxes=(("c1", 3),), held=(("c1", 2),))
    shown = image_out(frame_record("f2", 2), entry, annotation_type="detection")
    assert (shown.boxes, shown.held) == (3, 2)
    assert image_out(frame_record("f0", 0)).held == 0
