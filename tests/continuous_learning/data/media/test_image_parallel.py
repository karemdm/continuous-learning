from continuous_learning.data.media import image_parallel


def test_an_import_uses_the_cores_but_one_within_bounds(monkeypatch):
    for cores, threads in ((None, 1), (1, 1), (2, 1), (4, 3), (64, image_parallel.MAX_WORKERS)):
        monkeypatch.setattr(image_parallel.os, "cpu_count", lambda cores=cores: cores)
        assert image_parallel.worker_count() == threads


def test_a_prepared_file_has_nothing_stored_by_default():
    prepared = image_parallel.Prepared(image_parallel.Probe("a" * 16, 10))
    assert prepared.stored is None and prepared.probe.refused is None
