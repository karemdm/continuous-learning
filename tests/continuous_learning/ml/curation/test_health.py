import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.ml.curation.health import (
    HEALTH_FILE,
    MEASURE_VERSION,
    Thresholds,
    file_matches_id,
    is_current,
    issues_of,
    laplacian_variance,
    measure_image,
    read_health,
    write_health,
)


def save(path, array, name):
    target = path / name
    Image.fromarray(array.astype(np.uint8)).save(target)
    return target, hashlib.sha256(target.read_bytes()).hexdigest()[:16]


def noise(size=(120, 160), seed=0):
    return np.random.default_rng(seed).integers(0, 255, (*size, 3))


def test_a_sharp_picture_measures_higher_than_a_flat_one(tmp_path):
    sharp, sharp_id = save(tmp_path, noise(), "sharp.png")
    flat, flat_id = save(tmp_path, np.full((120, 160, 3), 128), "flat.png")
    a, b = measure_image(sharp, sharp_id), measure_image(flat, flat_id)
    assert a["readable"] and a["intact"] and (a["width"], a["height"]) == (160, 120)
    assert a["sharpness"] > 1000 > b["sharpness"] == 0 and b["contrast"] == 0
    assert 0.4 < a["brightness"] < 0.6 and a["aspect"] == pytest.approx(1.333, abs=0.001)


def test_a_wide_or_transparent_picture_is_measured_as_it_is_shown(tmp_path):
    grey = np.random.default_rng(0).integers(0, 64, (120, 160)) * 50 + 1000  # a 12-bit sensor range
    Image.fromarray(grey.astype(np.uint16)).save(tmp_path / "deep.png")
    deep = measure_image(tmp_path / "deep.png", "x")
    assert Thresholds().min_contrast < deep["contrast"] and 0.2 < deep["brightness"] < 0.8
    assert issues_of(deep, True, Thresholds()) == ["changed"]
    clear = np.zeros((120, 160, 4), dtype=np.uint8)  # black under fully transparent pixels: grey as shown
    Image.fromarray(clear, "RGBA").save(tmp_path / "clear.png")
    assert measure_image(tmp_path / "clear.png", "x")["brightness"] == pytest.approx(128 / 255, abs=0.01)


def test_only_a_readable_image_measured_by_an_older_rule_is_out_of_date(tmp_path):
    path, image_id = save(tmp_path, noise(), "a.png")
    measured = measure_image(path, image_id)
    assert measured["version"] == MEASURE_VERSION and is_current(measured)
    assert not is_current({**measured, "version": None}) and is_current({"readable": False, "intact": True})


def test_a_broken_or_changed_file_is_told_from_a_good_one(tmp_path):
    path, image_id = save(tmp_path, noise(), "a.png")
    assert file_matches_id(path, image_id)
    path.write_bytes(path.read_bytes()[:200])  # truncated: neither intact nor decodable
    assert measure_image(path, image_id) == {"readable": False, "intact": False}
    other, _ = save(tmp_path, noise(seed=1), "b.png")
    assert measure_image(other, image_id)["intact"] is False  # a readable file with other bytes: changed
    assert measure_image(tmp_path / "gone.png", image_id) == {"readable": False, "intact": False}


def test_laplacian_variance_of_a_tiny_picture_is_zero():
    assert laplacian_variance(np.zeros((2, 2), dtype=np.float32)) == 0.0


def test_the_issues_follow_the_thresholds():
    ok = {
        "readable": True,
        "intact": True,
        "width": 200,
        "height": 100,
        "aspect": 2.0,
        "brightness": 0.5,
        "contrast": 0.2,
        "sharpness": 300.0,
    }
    limits = Thresholds()
    assert issues_of(ok, True, limits) == []
    assert issues_of(ok, False, limits) == ["missing"]
    assert issues_of({"readable": False}, True, limits) == ["unreadable"]
    odd = {
        **ok,
        "intact": False,
        "width": 30,
        "height": 20,
        "aspect": 6.0,
        "contrast": 0.0,
        "brightness": 0.01,
        "sharpness": 1.0,
    }
    assert issues_of(odd, True, limits) == ["changed", "tiny", "odd_shape", "uniform", "dark", "blurry"]
    assert issues_of({**ok, "brightness": 0.99}, True, limits) == ["bright"]
    assert issues_of({**ok, "sharpness": 100.0}, True, Thresholds(min_sharpness=500)) == ["blurry"]


def test_the_measures_are_written_and_read_back_and_a_bad_file_is_damaged(tmp_path):
    assert read_health(tmp_path) == {}
    write_health(tmp_path, {"a": {"readable": True}})
    first = read_health(tmp_path)
    assert first == {"a": {"readable": True}} and read_health(tmp_path) is first  # kept while unchanged
    write_health(tmp_path, {"a": {"readable": True}, "b": {"readable": False}})
    assert set(read_health(tmp_path)) == {"a", "b"}  # a write of this process is read again at once
    (tmp_path / HEALTH_FILE).write_text(json.dumps({"format_version": 1, "images": [1]}))
    with pytest.raises(DamagedFile):
        read_health(tmp_path)
