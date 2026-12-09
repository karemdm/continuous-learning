import json

import pytest

from continuous_learning.core.errors_ml import ModelNotFound
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.ml.versions.models import (
    card_path,
    list_cards,
    models_dir,
    next_number,
    numbers,
    read_card,
    read_support,
    reserve_number,
    version_card,
    version_dir,
    write_card,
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


def test_a_version_card_is_read_only_for_its_type(tmp_path):
    write_card(tmp_path, 1, {"type": "classification"})
    assert version_card(tmp_path, "classification", 1)["type"] == "classification"
    with pytest.raises(ModelNotFound):
        version_card(tmp_path, "detection", 1)
    with pytest.raises(ModelNotFound):
        version_card(tmp_path, "classification", 2)
    card_path(tmp_path, 3).parent.mkdir(parents=True)
    card_path(tmp_path, 3).write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelNotFound):
        version_card(tmp_path, "classification", 3)
