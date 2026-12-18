from continuous_learning.core.phases import (
    DOWNLOAD,
    IMAGES,
    LABELS,
    MEASURE,
    announce,
    download_progress,
    stage_progress,
)


class Context:
    def __init__(self):
        self.calls = []

    def progress(self, done, total, unit="items", phase=None):
        self.calls.append((done, total, unit, phase))


def test_a_download_reports_bytes_in_the_download_phase():
    context = Context()
    download_progress(context)(5, 100)
    assert context.calls == [(5, 100, "bytes", DOWNLOAD)]


def test_a_step_of_the_server_is_announced_with_no_size():
    context = Context()
    announce(context, MEASURE)
    assert context.calls == [(0, 0, "items", "measure")]


def test_a_named_step_reports_its_phase_and_unit():
    context = Context()
    stage_progress(context, IMAGES)(1, 4)
    stage_progress(context, LABELS, "labels")(2, 4)
    assert context.calls == [(1, 4, "items", "images"), (2, 4, "labels", "labels")]
