import pytest

from continuous_learning.projects.image_records import ID_PATTERN, ImageRecord


def test_an_image_id_is_the_first_sixteen_hex_digits_of_the_hash():
    assert ID_PATTERN.match("0123456789abcdef")
    assert not ID_PATTERN.match("0123456789ABCDEF")
    assert not ID_PATTERN.match("0123456789abcde")


def test_record_round_trip():
    record = ImageRecord("a" * 16, "n.jpg", ("m.jpg",), ".jpg", "/x/n.jpg", 10, 4, 3, "t", "/x")
    assert ImageRecord.from_json(record.id, record.to_json()) == record


@pytest.mark.parametrize(
    ("source", "folder"),
    [("/x/y/n.jpg", "/x/y"), ("C:\\data\\set\\n.jpg", "C:/data/set"), ("sub/n.jpg", "sub"), ("n.jpg", "")],
)
def test_the_folder_of_a_record_is_the_folder_of_its_source(source, folder):
    record = ImageRecord("a" * 16, "n.jpg", (), ".jpg", source, 10, 4, 3, "t", "")
    assert record.folder == folder


@pytest.mark.parametrize(
    ("image_id", "changes"),
    [
        ("a" * 16, {"ext": "/../../../secret.txt"}),
        ("..\\..\\x", {}),
        ("a" * 16, {"masks": [{"id": "a" * 16, "ext": "/../x.txt"}]}),
        ("a" * 16, {"masks": [{"id": "../../x", "ext": ".png"}]}),
    ],
)
def test_a_record_naming_a_file_outside_the_store_is_refused(image_id, changes):
    record = ImageRecord("a" * 16, "n.jpg", (), ".jpg", "", 10, 4, 3, "t", "")
    with pytest.raises(ValueError):
        ImageRecord.from_json(image_id, {**record.to_json(), **changes})
