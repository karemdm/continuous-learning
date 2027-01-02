from continuous_learning.data.media import image_parallel


def test_a_prepared_file_has_nothing_stored_by_default():
    prepared = image_parallel.Prepared(image_parallel.Probe("a" * 16, 10))
    assert prepared.stored is None and prepared.probe.refused is None
