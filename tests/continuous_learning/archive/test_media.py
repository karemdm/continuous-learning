import hashlib
import json

from continuous_learning.archive import media
from continuous_learning.archive.media import (
    IMAGE_DAMAGED,
    IMAGE_MISSING,
    StoredFile,
    family_licences,
    held,
    is_intact,
    read_records,
    read_stored,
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
    image, other, mask, lost = "aa" + "1" * 14, "aa" + "2" * 14, "bb" + "1" * 14, "bb" + "2" * 14
    write(store / "aa" / f"{image}.png")
    write(store / "masks" / "bb" / f"{mask}.png")
    write(tmp_path / "secret.png")
    records = {
        image: {"ext": ".png", "masks": [{"id": mask, "ext": ".png"}, {"id": "../secret", "ext": ".png"}]},
        other: {"ext": ".png", "masks": [{"id": mask, "ext": ".png"}, {"id": lost, "ext": ".png"}]},
        "./../secret": {"ext": ".png"},
    }
    files, missing = store_files(records, tmp_path)
    assert files == [
        StoredFile(f"images/{image}.png", store / "aa" / f"{image}.png"),
        StoredFile(f"images/masks/{mask}.png", store / "masks" / "bb" / f"{mask}.png"),
    ]
    assert missing == 4


def test_a_store_file_is_intact_while_its_bytes_give_its_name(tmp_path):
    name = hashlib.sha256(b"photo").hexdigest()[:16] + ".jpg"
    item = StoredFile(f"images/{name}", write(tmp_path / name, b"photo"))
    assert is_intact(item)
    write(item.path, b"phot")
    assert not is_intact(item)


def test_a_folder_of_the_store_is_listed_once_and_a_missing_one_holds_nothing(tmp_path):
    write(tmp_path / "aa" / "a.png")
    (tmp_path / "aa" / "sub").mkdir()
    listed = {}
    assert held(tmp_path / "aa", listed) == {"a.png"}
    write(tmp_path / "aa" / "b.png")
    assert held(tmp_path / "aa", listed) == {"a.png"}  # kept from the first listing
    assert held(tmp_path / "zz", listed) == frozenset()


def test_a_store_file_is_read_once_with_its_hash_or_said_damaged_or_missing(tmp_path, monkeypatch):
    digest = hashlib.sha256(b"photo").hexdigest()
    item = StoredFile(f"images/{digest[:16]}.jpg", write(tmp_path / "p.jpg", b"photo"))
    read = read_stored(item)
    assert (read.data, read.sha256, read.state) == (b"photo", digest, "")
    monkeypatch.setattr(media, "HOLD_MAX", 2)
    assert (read_stored(item).data, read_stored(item).state) == (None, "")  # too large to hold: copied later
    write(item.path, b"phot")
    assert read_stored(item).state == IMAGE_DAMAGED
    monkeypatch.setattr(media, "HOLD_MAX", 100)
    assert read_stored(item).state == IMAGE_DAMAGED
    item.path.unlink()
    assert read_stored(item).state == IMAGE_MISSING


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
