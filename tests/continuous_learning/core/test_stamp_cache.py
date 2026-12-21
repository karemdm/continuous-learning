"""Tests of core.stamp_cache."""

from continuous_learning.core.stamp_cache import StampCache, file_stamp


def test_the_stamp_of_a_file_is_its_time_and_size(tmp_path):
    path = tmp_path / "a.json"
    path.write_text("{}", encoding="utf-8")
    info = path.stat()
    assert file_stamp(info) == (info.st_mtime_ns, 2)


def test_a_value_is_given_only_for_the_stamp_it_was_kept_with():
    cache = StampCache()
    cache.put_read("p1", (1, 10), cache.token(), "old")
    assert cache.get("p1", (1, 10)) == "old"
    assert cache.get("p1", (2, 10)) is None
    assert cache.get("p2", (1, 10)) is None


def test_a_write_replaces_the_value_even_with_the_same_stamp():
    cache = StampCache()
    cache.put_read("p1", (1, 10), cache.token(), "old")
    cache.put_written("p1", (1, 10), "new")
    assert cache.get("p1", (1, 10)) == "new"


def test_a_read_that_started_before_a_write_is_not_kept():
    cache = StampCache()
    token = cache.token()
    cache.put_written("p1", (1, 10), "new")
    cache.put_read("p1", (1, 10), token, "old")
    assert cache.get("p1", (1, 10)) == "new"
    token = cache.token()
    cache.drop("p2")
    cache.put_read("p2", (1, 10), token, "old")
    assert cache.get("p2", (1, 10)) is None


def test_drop_where_forgets_only_the_keys_that_match():
    cache = StampCache()
    for key in ("a1", "a2", "b1"):
        cache.put_written(key, (1, 1), key)
    cache.drop_where(lambda key: key.startswith("a"))
    assert [cache.get(key, (1, 1)) for key in ("a1", "a2", "b1")] == [None, None, "b1"]
