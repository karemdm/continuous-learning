from continuous_learning.core.phases import DOWNLOAD, MEASURE, announce, download_progress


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
