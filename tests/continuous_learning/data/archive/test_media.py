import json

from continuous_learning.data.archive.media import (
    StoredFile,
    family_licences,
    read_records,
    store_files,
    version_weights,
)
from continuous_learning.ml.catalog.families import Families


def write(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_records_are_read_as_written_or_empty(tmp_path):
    assert read_records(tmp_path) == {}
    write(tmp_path / "images.json", b"[")
    assert read_records(tmp_path) == {}
    write(
        tmp_path / "images.json",
        json.dumps({"format_version": 1, "images": {"ab": {"ext": ".png"}}}).encode(),
    )
    assert read_records(tmp_path) == {"ab": {"ext": ".png"}}


def test_store_files_lists_originals_then_masks_once_and_counts_the_missing(tmp_path):
    store = tmp_path / "store"
    write(store / "aa" / "aa01.png")
    write(store / "masks" / "mm" / "mm01.png")
    records = {
        "aa01": {"ext": ".png", "masks": [{"id": "mm01", "ext": ".png"}]},
        "aa02": {"ext": ".png", "masks": [{"id": "mm01", "ext": ".png"}, {"id": "mm02", "ext": ".png"}]},
    }
    files, missing = store_files(records, tmp_path)
    assert files == [
        StoredFile("images/aa01.png", store / "aa" / "aa01.png"),
        StoredFile("images/masks/mm01.png", store / "masks" / "mm" / "mm01.png"),
    ]
    assert missing == 2


def test_weights_take_the_licences_of_the_card_or_of_the_family(tmp_path):
    families = Families()
    family = families.select()[0]
    write(tmp_path / "m2" / "card.json", json.dumps({"family": family.id}).encode())
    entry = version_weights(tmp_path / "m2", ["b.pt", "a.pt"], families)
    assert entry == {
        "version": 2,
        "family": family.id,
        "files": ["a.pt", "b.pt"],
        "licences": family_licences(family.id, families)[0],
        "research_only": family_licences(family.id, families)[1],
    }
    card = {"family": "x", "licences": ["MIT"], "research_only": True}
    write(tmp_path / "m3" / "card.json", json.dumps(card).encode())
    assert version_weights(tmp_path / "m3", [], families)["licences"] == ["MIT"]
    assert version_weights(tmp_path / "m4", [], families)["licences"] == []
    assert family_licences("no-such-family", families) == ([], False)
