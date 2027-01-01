import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_ml import ModelFilesMissing, ModelNotFound
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.data.groups import save_groups
from continuous_learning.data.media.exclusions import Exclusions
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.curation.roles import record_role_change
from continuous_learning.ml.versions import models
from continuous_learning.ml.versions.data_state import labels_fingerprint
from continuous_learning.ml.versions.models import (
    RESERVED_FILE,
    RETIRED_FILE,
    card_path,
    check_ids,
    drop_unfinished,
    has_version,
    holder,
    lacks_model_files,
    list_cards,
    model_files,
    models_dir,
    next_number,
    numbers,
    read_card,
    read_check,
    read_support,
    require_model_files,
    reserve_number,
    retire_number,
    retired_highest,
    retired_types,
    stored_card,
    support_missing,
    version_card,
    version_dir,
    write_card,
    write_measure,
)


def test_numbers_start_at_one_and_follow_the_folders(tmp_path):
    assert numbers(tmp_path) == [] and next_number(tmp_path) == 1 and list_cards(tmp_path) == []
    write_card(tmp_path, 1, {"type": "classification"})
    write_card(tmp_path, 2, {"type": "classification"})
    (models_dir(tmp_path) / "notes").mkdir()
    (models_dir(tmp_path) / "m3.txt").write_text("not a model", encoding="utf-8")
    assert numbers(tmp_path) == [1, 2] and next_number(tmp_path) == 3


def test_a_card_is_written_once_and_never_replaced(tmp_path):
    write_card(tmp_path, 1, {"type": "classification", "head": {"head": "knn"}})
    before = card_path(tmp_path, 1).read_bytes()
    with pytest.raises(FileExistsError):
        write_card(tmp_path, 1, {"type": "classification", "head": {"head": "ridge"}})
    assert card_path(tmp_path, 1).read_bytes() == before
    card = read_card(tmp_path, 1)
    assert card["number"] == 1 and card["format_version"] == 1 and card["head"] == {"head": "knn"}


def test_a_damaged_card_is_left_out_of_the_list(tmp_path):
    write_card(tmp_path, 1, {"type": "classification"})
    write_card(tmp_path, 2, {"type": "classification"})
    card_path(tmp_path, 1).write_text("{not json", encoding="utf-8")
    assert [card["number"] for card in list_cards(tmp_path)] == [2]
    with pytest.raises(DamagedFile):
        read_card(tmp_path, 1)
    with pytest.raises(DamagedFile):
        read_card(tmp_path, 9)
    card_path(tmp_path, 2).write_text(
        json.dumps({"format_version": 1, "number": 7, "type": "classification"}), encoding="utf-8"
    )
    with pytest.raises(DamagedFile):  # the number inside must be the one of the folder
        read_card(tmp_path, 2)


def test_a_version_still_being_written_is_left_out_of_the_list_with_no_warning(tmp_path, caplog):
    write_card(tmp_path, 1, {"type": "classification"})
    reserve_number(tmp_path, "j0001")  # its folder is there, its card not yet
    with caplog.at_level("WARNING"):
        assert [card["number"] for card in list_cards(tmp_path)] == [1]
    assert "damaged_file" not in caplog.text


def test_the_list_can_be_limited_to_one_type(tmp_path):
    write_card(tmp_path, 1, {"type": "classification"})
    write_card(tmp_path, 2, {"type": "detection"})
    assert [card["number"] for card in list_cards(tmp_path, "classification")] == [1]
    assert [card["number"] for card in list_cards(tmp_path)] == [1, 2]


def test_a_reserved_number_is_never_given_twice_and_takes_its_card_later(tmp_path):
    first = reserve_number(tmp_path)
    second = reserve_number(tmp_path)
    assert (first, second) == (1, 2) and version_dir(tmp_path, 1).is_dir()
    assert list_cards(tmp_path) == []  # a reserved folder without a card is not a model yet
    write_card(tmp_path, 2, {"type": "classification"})
    assert [card["number"] for card in list_cards(tmp_path)] == [2]


def test_the_images_a_version_learned_from_are_kept_next_to_its_card(tmp_path):
    write_card(tmp_path, 1, {"type": "classification"}, ["b" * 16, "a" * 16])
    write_card(tmp_path, 2, {"type": "classification"})
    assert read_support(tmp_path, 1) == ["a" * 16, "b" * 16]
    assert read_support(tmp_path, 2) is None  # made without the list
    assert read_support(tmp_path, 9) is None
    (version_dir(tmp_path, 1) / "support.json").write_text("{not json", encoding="utf-8")
    assert read_support(tmp_path, 1) is None


def test_the_missing_support_is_counted_once_and_again_when_the_list_or_the_images_change(
    tmp_path, monkeypatch
):
    write_card(tmp_path, 1, {"type": "classification"}, ["a" * 16, "b" * 16, "c" * 16])
    known = {"a" * 16: 1, "b" * 16: 1}
    assert support_missing(tmp_path, 1, known) == 1
    monkeypatch.setattr(models, "read_ids", lambda path: pytest.fail("read again"))
    assert support_missing(tmp_path, 1, known) == 1  # the same images and the same file: kept
    monkeypatch.undo()
    assert (
        support_missing(tmp_path, 1, {"a" * 16: 1}) == 2
    )  # an image was excluded: the mapping is another one
    assert support_missing(tmp_path, 1, {"a" * 16: 1, "b" * 16: 1, "c" * 16: 1}) == 0  # restored
    support = version_dir(tmp_path, 1) / "support.json"
    support.write_text('{"format_version": 1, "ids": ["z"]}', encoding="utf-8")
    assert support_missing(tmp_path, 1, known) == 1  # the file changed by another program
    support.unlink()
    assert support_missing(tmp_path, 1, known) is None  # deleted


def test_a_new_version_does_not_count_with_the_list_of_the_one_it_replaces(tmp_path):
    write_card(tmp_path, 1, {"type": "classification"}, ["a" * 16])
    known = {"b" * 16: 1}
    assert support_missing(tmp_path, 1, known) == 1
    folder = version_dir(tmp_path, 1)
    for item in folder.iterdir():
        item.unlink()
    write_card(tmp_path, 1, {"type": "classification"}, ["b" * 16])  # the same number and the same size
    assert support_missing(tmp_path, 1, known) == 0


def test_the_images_kept_to_measure_are_kept_next_to_the_card_to_export_its_data(tmp_path):
    write_card(tmp_path, 1, {"type": "classification"}, ["a" * 16], ["d" * 16, "c" * 16])
    write_card(tmp_path, 2, {"type": "classification"}, ["a" * 16])
    assert read_check(tmp_path, 1) == ["c" * 16, "d" * 16]
    assert read_check(tmp_path, 2) is None  # made before the list was kept
    (version_dir(tmp_path, 1) / "check.json").write_text("[]", encoding="utf-8")
    assert read_check(tmp_path, 1) is None


def test_a_card_keeps_the_fingerprint_of_the_labels_it_learned_from(tmp_path):
    entries = {"a" * 16: LabelEntry("a" * 16, 1, "c001", "human"), "b" * 16: None}
    write_card(tmp_path, 1, {"type": "classification"}, entries=entries)
    write_card(tmp_path, 2, {"type": "classification"})
    assert read_card(tmp_path, 1)["data"] == {"fingerprint": labels_fingerprint(entries)}
    assert "data" not in read_card(tmp_path, 2)


def test_the_check_images_are_the_entries_kept_to_measure():
    entries = {
        "b" * 16: LabelEntry("b" * 16, 0, None, None, reference="c001"),
        "a" * 16: LabelEntry("a" * 16, 1, "c001", "human"),
        "c" * 16: None,
        "d" * 16: LabelEntry("d" * 16, 0, None, None, reference="c002"),
        "e" * 16: LabelEntry("e" * 16, 1, "c002", "human", reference="c002", seen=True),
    }
    assert check_ids(entries) == ["b" * 16, "d" * 16]


def test_a_version_card_is_read_only_for_its_type(tmp_path, caplog):
    write_card(tmp_path, 1, {"type": "classification"})
    assert version_card(tmp_path, "classification", 1)["type"] == "classification"
    with pytest.raises(ModelNotFound):
        version_card(tmp_path, "detection", 1)
    with pytest.raises(ModelNotFound):
        version_card(tmp_path, "classification", 2)
    assert "damaged_file" not in caplog.text  # a missing version is not a damaged file
    card_path(tmp_path, 3).parent.mkdir(parents=True)
    card_path(tmp_path, 3).write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelNotFound):
        version_card(tmp_path, "classification", 3)
    assert "damaged_file" in caplog.text


def test_a_job_that_resumes_takes_the_number_it_reserved_again_emptied(tmp_path):
    first = reserve_number(tmp_path, "j0007")
    (version_dir(tmp_path, first) / "answers.json").write_text("{}", encoding="utf-8")
    (version_dir(tmp_path, first) / "weights").mkdir()
    other = reserve_number(tmp_path, "j0008")
    assert (first, other) == (1, 2) and holder(tmp_path, 1) == "j0007"
    assert reserve_number(tmp_path, "j0007") == 1  # no empty folder left behind, no gap
    assert [item.name for item in version_dir(tmp_path, 1).iterdir()] == [RESERVED_FILE]
    write_card(tmp_path, 1, {"type": "classification"})
    assert not (version_dir(tmp_path, 1) / RESERVED_FILE).exists() and holder(tmp_path, 1) is None
    assert reserve_number(tmp_path, "j0007") == 3  # a finished version is never taken again


def test_at_start_only_the_unfinished_versions_of_jobs_that_do_not_resume_go(tmp_path):
    reserve_number(tmp_path, "j0001")  # m1: its job resumes
    reserve_number(tmp_path, "j0002")  # m2: its job does not
    (version_dir(tmp_path, 2) / "answers.json").write_text("{}", encoding="utf-8")
    reserve_number(tmp_path)  # m3: empty, reserved before the record existed
    write_card(tmp_path, 4, {"type": "classification"})  # m4: a version
    version_dir(tmp_path, 5).mkdir()
    (version_dir(tmp_path, 5) / "weights.pt").write_bytes(b"x")  # m5: files, no card, no record: kept
    reserve_number(tmp_path, "j0006")  # m6: its job does not resume, but it has a card
    write_card(tmp_path, 6, {"type": "classification"})
    assert drop_unfinished(tmp_path, {"j0001"}) == [2, 3]
    assert numbers(tmp_path) == [1, 4, 5, 6] and next_number(tmp_path) == 7


def test_a_deleted_number_is_kept_per_annotation_type_too(tmp_path):
    assert retired_types(tmp_path) == {}
    reserve_number(tmp_path)
    retire_number(tmp_path, 3)  # an older caller names no type
    assert retired_types(tmp_path) == {} and retired_highest(tmp_path) == 3
    retire_number(tmp_path, 2, "classification")
    retire_number(tmp_path, 5, "detection")
    retire_number(tmp_path, 1, "classification")  # a smaller number never lowers the highest of the type
    assert retired_types(tmp_path) == {"classification": 2, "detection": 5} and retired_highest(tmp_path) == 5
    (models_dir(tmp_path) / "retired.json").write_text('{"format_version": 1, "types": [1]}')
    assert retired_types(tmp_path) == {}


def test_a_version_exists_when_its_card_of_that_type_can_be_read(tmp_path):
    write_card(tmp_path, 1, {"type": "classification"})
    (models_dir(tmp_path) / "m2").mkdir()
    (models_dir(tmp_path) / "m2" / "card.json").write_text("not json")
    assert has_version(tmp_path, "classification", 1)
    assert not has_version(tmp_path, "detection", 1)
    assert not has_version(tmp_path, "classification", 2)  # damaged
    assert not has_version(tmp_path, "classification", 3) and not has_version(
        tmp_path, "classification", None
    )


def test_a_measure_is_flagged_when_the_excluded_images_or_the_roles_changed_since(tmp_path):
    exclusions = Exclusions(SimpleNamespace(lock=lambda _pid: nullcontext(), path_of=lambda _pid: tmp_path))
    write_card(tmp_path, 1, {"type": "classification", "created": "2026-01-01T00:00:00+00:00"})
    assert "measure_not_comparable" not in read_card(tmp_path, 1) and "exclusions" not in read_card(
        tmp_path, 1
    )
    exclusions.exclude("p1", ["a"])
    assert read_card(tmp_path, 1)["measure_not_comparable"] == ["exclusions"]
    write_card(tmp_path, 2, {"type": "classification", "created": "2026-01-01T00:00:00+00:00"})
    made_with = read_card(tmp_path, 2)
    assert made_with["exclusions"]["n"] == 1 and "measure_not_comparable" not in made_with
    exclusions.restore("p1", ["a"])
    assert read_card(tmp_path, 1).get("measure_not_comparable") is None  # back to the set it was made with
    assert read_card(tmp_path, 2)["measure_not_comparable"] == ["exclusions"]
    record_role_change(tmp_path, "classification", ["x"])
    assert read_card(tmp_path, 1)["measure_not_comparable"] == ["roles"]  # its set is not known: by the time


def test_a_role_change_flags_only_the_versions_of_its_type_whose_set_kept_to_measure_differs(tmp_path):
    made = "2026-01-01T00:00:00+00:00"
    write_card(tmp_path, 1, {"type": "classification", "created": made}, [], ["a", "b"])
    write_card(tmp_path, 2, {"type": "detection", "created": made}, [], ["a"])
    record_role_change(tmp_path, "detection", ["a", "c"])
    assert "measure_not_comparable" not in read_card(tmp_path, 1)  # another type changed
    assert read_card(tmp_path, 2)["measure_not_comparable"] == ["roles"]
    record_role_change(tmp_path, "classification", ["a", "b", "c"])
    assert read_card(tmp_path, 1)["measure_not_comparable"] == ["roles"]
    record_role_change(tmp_path, "classification", ["b", "a"])  # the change undone: the same set again
    assert [card.get("measure_not_comparable") for card in list_cards(tmp_path)] == [None, ["roles"]]
    write_measure(tmp_path, 2, {"summary": 1}, "2026-02-02T00:00:00+00:00", ["a"])
    record_role_change(tmp_path, "detection", ["a"])
    assert "measure_not_comparable" not in read_card(tmp_path, 2)  # measured again on the set kept now


def test_measuring_again_takes_the_set_of_that_moment_as_its_basis(tmp_path):
    exclusions = Exclusions(SimpleNamespace(lock=lambda _pid: nullcontext(), path_of=lambda _pid: tmp_path))
    write_card(tmp_path, 1, {"type": "classification", "created": "2026-01-01T00:00:00+00:00"})
    exclusions.exclude("p1", ["a"])
    assert read_card(tmp_path, 1)["measure_not_comparable"] == ["exclusions"]
    write_measure(tmp_path, 1, {"summary": 1}, "2026-02-02T00:00:00+00:00")
    assert "measure_not_comparable" not in read_card(tmp_path, 1)


def test_a_card_is_read_once_while_its_file_keeps_its_stamp(tmp_path, monkeypatch):
    write_card(tmp_path, 1, {"type": "classification", "head": {"head": "knn"}})
    first = read_card(tmp_path, 1)
    first["head"]["head"] = "changed by a caller"
    monkeypatch.setattr(models, "read_json", lambda *args: pytest.fail("read again"))
    assert read_card(tmp_path, 1)["head"] == {"head": "knn"}  # kept, and a copy each time
    monkeypatch.undo()
    card_path(tmp_path, 1).write_text(
        json.dumps({"format_version": 1, "number": 1, "type": "detection"}), encoding="utf-8"
    )
    assert read_card(tmp_path, 1)["type"] == "detection"  # the file changed by another program


def test_the_list_reads_the_excluded_images_and_the_roles_once(tmp_path, monkeypatch):
    for number in (1, 2, 3):
        write_card(tmp_path, number, {"type": "classification"})
    calls = []
    real = models.measure_basis
    monkeypatch.setattr(models, "measure_basis", lambda folder: calls.append(folder) or real(folder))
    assert [card["number"] for card in list_cards(tmp_path)] == [1, 2, 3] and calls == [tmp_path]


def test_a_version_keeps_the_near_duplicate_groups_of_its_examples_and_images_kept_to_measure(tmp_path):
    save_groups(tmp_path, "fp", 0.95, {"a" * 16: "g1", "c" * 16: "g1", "z" * 16: "g2"})
    write_card(tmp_path, 1, {"type": "classification"}, ["a" * 16], ["c" * 16, "d" * 16])
    near = json.loads((version_dir(tmp_path, 1) / "near.json").read_text(encoding="utf-8"))
    assert near["groups"] == {"a" * 16: "g1", "c" * 16: "g1"}  # only its images; d is its own group


def test_a_version_without_a_file_of_its_model_is_told_apart_and_refused(tmp_path):
    assert model_files({"artefact": {"kind": "weights", "file": "weights/model.pt"}}) == ("weights/model.pt",)
    assert model_files({"artefact": {"kind": "head", "files": ["head.npz"]}}) == ("head.npz",)
    assert model_files({}) == ()
    write_card(tmp_path, 1, {"type": "detection", "artefact": {"files": ["weights/model.json"]}})
    write_card(tmp_path, 2, {"type": "detection"})  # lists no file: nothing to miss
    first, second = read_card(tmp_path, 1), read_card(tmp_path, 2)
    assert lacks_model_files(tmp_path, first) and not lacks_model_files(tmp_path, second)
    with pytest.raises(ModelFilesMissing) as refused:
        require_model_files(tmp_path, first)
    assert (refused.value.code, refused.value.params) == ("model_files_missing", {"model": 1})
    (version_dir(tmp_path, 1) / "weights").mkdir()
    (version_dir(tmp_path, 1) / "weights" / "model.json").write_text("{}", encoding="utf-8")
    assert not lacks_model_files(tmp_path, first)
    require_model_files(tmp_path, first)


def test_a_retired_file_or_a_reservation_that_cannot_be_read_counts_for_nothing(tmp_path):
    models_dir(tmp_path).mkdir(parents=True)
    (models_dir(tmp_path) / RETIRED_FILE).write_text("{", encoding="utf-8")
    assert retired_highest(tmp_path) == 0
    version_dir(tmp_path, 1).mkdir()
    (version_dir(tmp_path, 1) / RESERVED_FILE).write_text("{", encoding="utf-8")
    assert holder(tmp_path, 1) is None


def test_a_number_taken_meanwhile_gives_the_next_one(tmp_path, monkeypatch):
    version_dir(tmp_path, 1).mkdir(parents=True)  # a folder another call made after the number was read
    monkeypatch.setattr(models, "next_number", lambda project_dir: 1)
    assert reserve_number(tmp_path) == 2


def test_a_list_of_support_images_that_is_missing_gives_no_count(tmp_path):
    assert support_missing(tmp_path, 1, set()) is None


def test_a_card_whose_file_vanished_while_it_was_read_is_damaged(tmp_path):
    class Gone:
        def stat(self):
            raise OSError("gone")

    with pytest.raises(DamagedFile):
        stored_card(tmp_path / "card.json", Gone())
