import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.families_cmd import families_text, list_families

FAMILIES = [
    {"id": "cls-memory-dinov2", "functionality": "classification", "approach": "memory"},
    {"id": "fake-detect", "functionality": "detection", "approach": "finetune"},
    {"id": "det-finetune-dfine", "functionality": "detection", "approach": "finetune"},
]


class FakeTransport:
    def __init__(self):
        self.paths = []

    def call(self, method, path, body=None):
        self.paths.append(path)
        return {"families": FAMILIES, "test_families": False}


def test_learn_help_points_to_the_families_command_not_to_a_route(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["learn", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "families command" in out and "/api/families" not in out


def test_every_family_is_asked_without_a_type_and_the_test_ones_are_left_out():
    transport = FakeTransport()
    result = list_families(transport, build_parser().parse_args(["families"]))
    assert transport.paths == ["/api/families"]
    assert [item["id"] for item in result["families"]] == ["cls-memory-dinov2", "det-finetune-dfine"]


def test_a_type_narrows_the_ask_and_a_wrong_one_is_refused(capsys):
    transport = FakeTransport()
    list_families(transport, build_parser().parse_args(["families", "--type", "detection"]))
    assert transport.paths == ["/api/families?functionality=detection"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(["families", "--type", "nope"])
    assert "invalid choice" in capsys.readouterr().err


def test_each_family_is_one_line_with_its_type_approach_state_and_variants():
    detector = {
        **FAMILIES[2],
        "status": "installed",
        "defaults": {"cpu": {"variant": "n"}},
        "variants": [
            {"id": "atto", "weights": {"cached": True}},
            {"id": "n", "weights": {"cached": False}},
            {"id": "x", "weights": None},
        ],
    }
    lines = families_text({"families": [FAMILIES[0], detector]}).splitlines()
    assert lines[0].split() == ["ID", "Type", "Approach", "State", "Variants"]
    assert lines[1].split() == ["cls-memory-dinov2", "classification", "memory", "-", "-"]
    assert lines[2].split(None, 4) == [
        "det-finetune-dfine",
        "detection",
        "finetune",
        "ready",
        "atto*, n (default), x",
    ]
    assert lines[3].startswith("* weights downloaded")
    assert families_text({"families": []}) == "No families."


def test_the_default_mark_is_on_the_variant_of_the_recommended_device():
    family = {
        **FAMILIES[2],
        "recommended_device": "cpu",
        "defaults": {"cuda": {"variant": "x"}, "cpu": {"variant": "n"}},
        "variants": [{"id": "n"}, {"id": "x"}],
    }
    assert families_text({"families": [family]}).splitlines()[1].split(None, 4)[4] == "n (default), x"
