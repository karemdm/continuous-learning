"""Tests of core.errors_data."""

import pytest

from continuous_learning.core.errors import IMAGE_REFUSAL_CODES
from continuous_learning.core.errors_data import ImageRefused, VideoMissing


def test_an_image_is_refused_only_with_a_refusal_code():
    code = sorted(IMAGE_REFUSAL_CODES)[0]
    assert ImageRefused(code).code == code
    with pytest.raises(ValueError):
        ImageRefused("not_a_refusal")


def test_a_missing_video_lets_its_job_resume_and_shows_only_its_name():
    error = VideoMissing("C:/clips/walk.mp4", "walk.mp4")
    assert error.resumable is True and error.public_params == {"name": "walk.mp4"}
    assert "walk.mp4" in error.translate("en") and "walk.mp4" in error.translate("pt")
    assert ImageRefused(sorted(IMAGE_REFUSAL_CODES)[0]).resumable is False
