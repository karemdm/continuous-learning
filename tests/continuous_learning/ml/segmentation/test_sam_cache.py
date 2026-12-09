import os
import time

import pytest

from continuous_learning.ml.segmentation.sam_cache import STALE_SECONDS, SamCache


def writer(content=b"x" * 100):
    def write(image_id, target):
        target.write_bytes(content)

    return write


def test_the_second_fetch_of_an_image_is_a_hit_and_runs_no_encoder(tmp_path):
    cache = SamCache(tmp_path, "sam21", "tiny")
    calls = []

    def encode(image_id, target):
        calls.append(image_id)
        target.write_bytes(b"embedding")

    first = cache.fetch("img1", encode)
    second = cache.fetch("img1", encode)
    assert (first.hit, second.hit) == (False, True) and first.path == second.path
    assert calls == ["img1"] and (cache.hits, cache.misses) == (1, 1)
    assert first.path == tmp_path / "cache" / "sam" / "sam21" / "tiny" / "img1.f16.npz"


def test_another_variant_or_precision_is_another_file(tmp_path):
    base = SamCache(tmp_path, "sam21", "tiny")
    base.fetch("img1", writer())
    assert not SamCache(tmp_path, "sam21", "small").has("img1")
    assert not SamCache(tmp_path, "sam21", "tiny", "f32").has("img1")
    assert base.missing(["img1", "img2"]) == ["img2"]


def test_an_encoder_that_writes_nothing_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        SamCache(tmp_path, "sam21", "tiny").fetch("img1", lambda image_id, target: None)


@pytest.mark.parametrize("bad", ["", "../x", "a/b", "a\\b", ".hidden"])
def test_an_id_that_would_leave_the_folder_is_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        SamCache(tmp_path, "sam21", "tiny").path_of(bad)


def test_bad_settings_are_refused(tmp_path):
    with pytest.raises(ValueError):
        SamCache(tmp_path, "sam21", "tiny", "f8")
    with pytest.raises(ValueError):
        SamCache(tmp_path, "sam21", "tiny", ceiling=0)
    with pytest.raises(ValueError):
        SamCache(tmp_path, "../sam21", "tiny")


def test_the_ceiling_evicts_the_least_recently_used_and_keeps_the_job_files(tmp_path):
    cache = SamCache(tmp_path, "sam21", "tiny", ceiling=250)
    for number, name in enumerate(["old", "mid", "new"]):
        cache.fetch(name, writer())
        os.utime(cache.path_of(name), (1000 + number, 1000 + number))
    os.utime(cache.path_of("old"), (2000, 2000))  # a read makes it the most recent
    assert cache.enforce_ceiling() == 1
    assert cache.missing(["old", "mid", "new"]) == ["mid"]
    tight = SamCache(tmp_path, "sam21", "tiny", ceiling=1)
    assert tight.enforce_ceiling(keep=["old", "new"]) == 0 and tight.stats().files == 2


def test_a_hit_refreshes_the_time_of_the_file(tmp_path):
    cache = SamCache(tmp_path, "sam21", "tiny")
    cache.fetch("a", writer())
    os.utime(cache.path_of("a"), (1000, 1000))
    cache.fetch("a", writer())
    assert cache.path_of("a").stat().st_mtime > 1000
    cache.touch("missing")  # nothing to touch: no error


def test_stats_count_this_variant_and_the_whole_folder(tmp_path):
    cache = SamCache(tmp_path, "sam21", "tiny", ceiling=1000)
    cache.fetch("a", writer())
    SamCache(tmp_path, "sam21", "small").fetch("b", writer(b"y" * 50))
    stats = cache.stats()
    assert (stats.files, stats.bytes, stats.total_bytes, stats.ceiling) == (1, 100, 150, 1000)
    assert SamCache(tmp_path / "empty", "sam21", "tiny").stats().total_bytes == 0


def test_prune_removes_only_old_unfinished_writes(tmp_path):
    cache = SamCache(tmp_path, "sam21", "tiny")
    cache.fetch("a", writer())
    old, fresh = cache.temporary_of("old"), cache.temporary_of("fresh")
    old.write_bytes(b"1")
    fresh.write_bytes(b"1")
    os.utime(old, (1, 1))
    assert cache.prune(now=time.time()) == 1
    assert not old.exists() and fresh.exists() and cache.has("a")
    assert cache.prune(now=time.time() + STALE_SECONDS + 10) == 1
    assert SamCache(tmp_path / "none", "sam21", "tiny").prune() == 0
