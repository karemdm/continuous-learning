from pathlib import Path

from continuous_learning.data.media.image_records import ID_LENGTH, ID_PATTERN, ImageRecord, ImportReport


def test_an_image_id_is_the_first_sixteen_hex_digits_of_the_hash():
    assert ID_LENGTH == 16
    assert ID_PATTERN.match("0123456789abcdef")
    assert not ID_PATTERN.match("0123456789ABCDEF")
    assert not ID_PATTERN.match("0123456789abcde")


def test_an_import_report_has_a_field_for_each_outcome():
    names = set(ImportReport.__dataclass_fields__)
    assert {"added", "duplicates", "refused"} <= names


def test_record_round_trip():
    record = ImageRecord("a" * 16, "n.jpg", ("m.jpg",), ".jpg", "/x/n.jpg", 10, 4, 3, "t", "/x")
    assert ImageRecord.from_json(record.id, record.to_json()) == record
    assert isinstance(Path(record.source), Path)
