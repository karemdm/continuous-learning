import os
import time

import pytest

from continuous_learning.ml.segmentation.sam_cache import STALE_SECONDS, TEMPORARY, SamCache


def put(cache, image_id, content=b"x" * 100):
    """Write an embedding file as the worker does."""
    target = cache.path_of(image_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)


def test_the_path_of_an_embedding_names_component_variant_and_precision(tmp_path):
    cache = SamCache(tmp_path, "sam21", "tiny")
    assert cache.path_of("img1") == tmp_path / "cache" / "sam" / "sam21" / "tiny" / "img1.f16.npz"


def test_another_variant_or_precision_is_another_file(tmp_path):
    base = SamCache(tmp_path, "sam21", "tiny")
    put(base, "img1")
    assert not SamCache(tmp_path, "sam21", "small").has("img1")
    assert not SamCache(tmp_path, "sam21", "tiny", "f32").has("img1")
    assert base.missing(["img1", "img2"]) == ["img2"]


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
        put(cache, name)
        os.utime(cache.path_of(name), (1000 + number, 1000 + number))
    os.utime(cache.path_of("old"), (2000, 2000))  # a read makes it the most recent
    assert cache.enforce_ceiling() == 1
    assert cache.missing(["old", "mid", "new"]) == ["mid"]
    tight = SamCache(tmp_path, "sam21", "tiny", ceiling=1)
    assert tight.enforce_ceiling(keep=["old", "new"]) == 0 and tight.stats().files == 2


def test_touch_refreshes_the_time_of_the_file(tmp_path):
    cache = SamCache(tmp_path, "sam21", "tiny")
    put(cache, "a")
    os.utime(cache.path_of("a"), (1000, 1000))
    cache.touch("a")
    assert cache.path_of("a").stat().st_mtime > 1000
    cache.touch("missing")  # nothing to touch: no error


def test_stats_count_this_variant_and_the_whole_folder(tmp_path):
    cache = SamCache(tmp_path, "sam21", "tiny", ceiling=1000)
    put(cache, "a")
    put(SamCache(tmp_path, "sam21", "small"), "b", b"y" * 50)
    stats = cache.stats()
    assert (stats.files, stats.bytes, stats.total_bytes, stats.ceiling) == (1, 100, 150, 1000)
    assert SamCache(tmp_path / "empty", "sam21", "tiny").stats().total_bytes == 0


def test_prune_removes_only_old_unfinished_writes(tmp_path):
    cache = SamCache(tmp_path, "sam21", "tiny")
    put(cache, "a")
    old = cache.path_of("old").with_name("old.f16.npz" + TEMPORARY)
    fresh = cache.path_of("fresh").with_name("fresh.f16.npz" + TEMPORARY)
    old.write_bytes(b"1")
    fresh.write_bytes(b"1")
    os.utime(old, (1, 1))
    assert cache.prune(now=time.time()) == 1
    assert not old.exists() and fresh.exists() and cache.has("a")
    assert cache.prune(now=time.time() + STALE_SECONDS + 10) == 1
    assert SamCache(tmp_path / "none", "sam21", "tiny").prune() == 0
