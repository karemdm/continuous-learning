from continuous_learning.projects.image_records import ID_PATTERN, ImageRecord


def test_an_image_id_is_the_first_sixteen_hex_digits_of_the_hash():
    assert ID_PATTERN.match("0123456789abcdef")
    assert not ID_PATTERN.match("0123456789ABCDEF")
    assert not ID_PATTERN.match("0123456789abcde")


def test_record_round_trip():
    record = ImageRecord("a" * 16, "n.jpg", ("m.jpg",), ".jpg", "/x/n.jpg", 10, 4, 3, "t", "/x")
    assert ImageRecord.from_json(record.id, record.to_json()) == record
