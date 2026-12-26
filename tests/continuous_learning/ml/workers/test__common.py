import json

import numpy as np

from continuous_learning.ml.versions.card_warnings import KEPT
from continuous_learning.ml.workers import _common
from continuous_learning.ml.workers._common import (
    PART,
    counts_in_levels,
    kept_outputs,
    normalise,
    read_lines,
    readable_npz,
    save_npz,
)


def test_read_lines_skips_blank_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert read_lines(path) == [{"a": 1}, {"a": 2}]


def test_normalise_keeps_zero_rows_at_zero():
    result = normalise(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(result, [[0.6, 0.8], [0.0, 0.0]]) and result.dtype == np.float32


def test_only_a_complete_image_or_one_with_an_absent_class_counts_in_the_levels():
    assert counts_in_levels({"complete": True}) and counts_in_levels({"absent": ["cat"]})
    assert not counts_in_levels({"complete": False, "absent": []}) and not counts_in_levels({})


def test_a_file_is_written_whole_under_its_name_and_no_part_file_is_left(tmp_path):
    path = tmp_path / "regions" / "i1.npz"
    save_npz(path, probs=np.ones((1, 2, 2), dtype=np.float16))
    assert [item.name for item in path.parent.iterdir()] == ["i1.npz"] and readable_npz(path)
    with np.load(path) as stored:
        assert stored["probs"].shape == (1, 2, 2)


def test_a_cut_or_broken_file_is_not_readable(tmp_path):
    whole = tmp_path / "whole.npz"
    save_npz(whole, a=np.arange(100))
    cut = tmp_path / "cut.npz"
    cut.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    (tmp_path / "broken.npz").write_bytes(b"not a zip")
    assert readable_npz(whole)
    assert not readable_npz(cut) and not readable_npz(tmp_path / "broken.npz")
    assert not readable_npz(tmp_path / "missing.npz")


def test_only_whole_files_of_the_images_asked_for_are_kept(tmp_path):
    folder = tmp_path / "regions"
    for name in ("i1", "i2", "gone"):
        save_npz(folder / f"{name}.npz", a=np.zeros(2))
    (folder / "i3.npz").write_bytes(b"cut")  # the crash came while it was written
    (folder / f"i4.npz{PART}").write_bytes(b"half")
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    assert kept_outputs(folder, ["i1", "i2", "i3", "i4"]) == {"i1", "i2"}
    assert sorted(item.name for item in folder.iterdir()) == ["i1.npz", "i2.npz"]
    assert kept_outputs(tmp_path / "new", ["i1"]) == set() and (tmp_path / "new").is_dir()


def test_normalise_keeps_a_zero_row_and_takes_the_epsilon_of_the_caller():
    rows = np.array([[3.0, 4.0], [0.0, 0.0], [3e-7, 4e-7]])
    assert np.allclose(_common.normalise(rows)[0], [0.6, 0.8]) and _common.normalise(rows).dtype == np.float32
    assert not _common.normalise(rows)[1].any()
    assert np.linalg.norm(_common.normalise(rows, 1e-6)[2]) < 0.6


class Said:
    def __init__(self):
        self.logs, self.warnings, self.messages = [], [], []

    def log(self, message):
        self.logs.append(message)

    def warning(self, code, message, params):
        self.warnings.append((code, params))
        self.messages.append(message)


def test_a_training_lengthened_past_the_epochs_asked_says_it_in_the_log_and_on_the_card():
    said = Said()
    _common.tell_extended(said, 2, 60, 300)
    assert said.logs == ["2 epochs asked, 60 run: at least 300 optimiser steps"]
    assert said.warnings == [(_common.EPOCHS_EXTENDED, {"asked": 2, "epochs": 60, "steps": 300})]
    assert set(KEPT[_common.EPOCHS_EXTENDED]) == {"asked", "epochs", "steps"}  # the card keeps them
    quiet = Said()
    _common.tell_extended(quiet, 20, 20, 300)
    assert quiet.logs == [] and quiet.warnings == []


def test_a_warm_start_takes_a_version_with_the_same_classes_and_skips_any_other_with_a_warning(tmp_path):
    folder = tmp_path / "weights"
    folder.mkdir()
    description = {"classes": ["a", "b"], "file": "model.npz"}
    (folder / "model.json").write_text(json.dumps(description), encoding="utf-8")
    said = Said()
    assert _common.warm_start_weights(str(folder / "model.npz"), ["a", "b"], said) == folder / "model.npz"
    assert _common.warm_start_weights(str(folder / "model.npz"), ["b", "a"], said) is None
    assert _common.warm_start_weights(str(tmp_path / "nowhere" / "model.npz"), ["a", "b"], said) is None
    assert [params["reason"] for _, params in said.warnings] == ["classes", "unreadable"]
    assert _common.warm_start_weights(None, ["a", "b"], said) is None and len(said.warnings) == 2


class Engine:
    """An engine that saves and loads a named file and keeps what it was given."""

    def __init__(self) -> None:
        self.size = 320
        self.loaded: tuple = ()

    def save(self, folder):
        (folder / "model.npz").write_bytes(b"w")
        return "model.npz"

    def load(self, folder, classes, file):
        self.loaded = (folder, classes, file)


def test_a_written_version_loads_back_with_its_classes_size_and_extra_fields(tmp_path):
    _common.write_version(tmp_path, Engine(), ["a", "b"], tile=512)
    folder = tmp_path / "weights"
    assert json.loads((folder / "model.json").read_text(encoding="utf-8")) == {
        "classes": ["a", "b"],
        "size": 320,
        "tile": 512,
        "file": "model.npz",
    }
    engine = Engine()
    engine.size = 0
    classes, description = _common.load_version(str(folder / "model.npz"), engine)
    assert classes == ["a", "b"] and description["tile"] == 512
    assert engine.size == 320 and engine.loaded == (folder, ["a", "b"], "model.npz")


def test_an_unreadable_image_is_warned_about_with_its_reason_when_there_is_one():
    said = Said()
    _common.warn_unreadable(said, "a", OSError("broken"))
    _common.warn_unreadable(said, "b")
    assert said.warnings == [("bad_image", {"image": "a"}), ("bad_image", {"image": "b"})]
    assert said.messages == ["cannot read a: broken", "cannot read b"]
