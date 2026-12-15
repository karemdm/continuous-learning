import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.learn_cmd import start_learn


def test_help_names_the_options(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["learn", "--help"])
    assert "--help" in capsys.readouterr().out


class FakeTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        return {"id": "j1", "state": "queued"}


def run_learn(*options):
    args = build_parser().parse_args(["learn", "--project", "p0001", "--no-wait", *options])
    transport = FakeTransport()
    start_learn(transport, args)
    return transport.calls[0]


def test_classification_learns_through_learn():
    method, path, body = run_learn("--download")
    assert (method, path) == ("POST", "/api/projects/p0001/types/classification/learn")
    assert body == {"consent": True}


def test_detection_trains_the_smallest_family_by_default():
    _, path, body = run_learn("--type", "detection", "--device", "cpu")
    assert path == "/api/projects/p0001/types/detection/train"
    assert body["family"] == "det-matching-ntt" and body["variant"] == "tiny-vits14"
    assert body["device"] == "cpu"


def test_segmentation_trains_and_a_chosen_family_overrides():
    _, path, body = run_learn("--type", "segmentation")
    assert path.endswith("/segmentation/train") and body["family"] == "ins-matching-ntt"
    _, _, body = run_learn("--type", "detection", "--family", "det-finetune-dfine", "--variant", "n")
    assert body["family"] == "det-finetune-dfine" and body["variant"] == "n"
