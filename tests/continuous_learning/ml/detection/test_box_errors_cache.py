from continuous_learning.ml.detection.box_errors_cache import ErrorsCache, fingerprint
from continuous_learning.ml.versions.models import version_dir
from continuous_learning.ml.versions.versions import write_answers


def test_a_key_is_built_once_and_the_oldest_view_is_dropped(tmp_path):
    calls = []

    def build():
        calls.append(1)
        return [], {}

    cache = ErrorsCache(kept=2)
    for number in (1, 1, 2, 3, 3):
        cache.get(("p", "detection", number, "f"), build)
    assert len(calls) == 3 and list(cache.views) == [("p", "detection", 2, "f"), ("p", "detection", 3, "f")]
    cache.get(("p", "detection", 1, "f"), build)
    assert len(calls) == 4


def test_the_fingerprint_changes_with_a_label_stamp_or_the_answers(tmp_path):
    version_dir(tmp_path, 1).mkdir(parents=True)
    plain = fingerprint(tmp_path, 1, {"a": (1, 2)})
    assert fingerprint(tmp_path, 1, {"a": (1, 2)}) == plain
    assert fingerprint(tmp_path, 1, {"a": (1, 3)}) != plain
    write_answers(tmp_path, 1, {"a": {"boxes": []}})
    assert fingerprint(tmp_path, 1, {"a": (1, 2)}) != plain
