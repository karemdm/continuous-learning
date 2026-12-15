"""Tests of ``data/formats/voc.py``."""

from xml.etree import ElementTree

import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable, BoxFileUnsafe
from continuous_learning.data.formats.boxes import BoxImage
from continuous_learning.data.formats.voc import scan_voc, voc_path, voc_text
from continuous_learning.projects.project_models import ProjectClass

SIZE = (100, 50)


def box_object(name="Crack", corners=(10, 5, 30, 15), extra=""):
    left, top, right, bottom = corners
    return (
        f"<object><name>{name}</name>{extra}<bndbox><xmin>{left}</xmin><ymin>{top}</ymin>"
        f"<xmax>{right}</xmax><ymax>{bottom}</ymax></bndbox></object>"
    )


def write_voc(
    path, filename, body="", size="<size><width>1</width><height>1</height><depth>3</depth></size>"
):
    path.parent.mkdir(parents=True, exist_ok=True)
    named = f"<filename>{filename}</filename>" if filename else ""
    path.write_text(
        f'<?xml version="1.0" encoding="utf-8"?><annotation>{named}{size}{body}</annotation>',
        encoding="utf-8",
    )
    return path


@pytest.fixture
def folder(tmp_path, make_image):
    for number, name in enumerate(("a.jpg", "b.jpg"), start=1):
        make_image(tmp_path / name, seed=number, size=SIZE)
    return tmp_path


def test_a_folder_gives_the_boxes_the_objects_it_refuses_and_the_images_not_found(folder):
    write_voc(
        folder / "a.xml",
        "a.jpg",
        box_object()
        + box_object("Free", (50, 10, 80, 30))
        + "<object><name>Crack</name><polygon><x1>1</x1></polygon></object>"
        + box_object("Crack", ("x", 5, 30, 15))
        + box_object("Crack", (1, 5, "inf", 15))
        + box_object("", (1, 5, 30, 15))
        + "<object><name>Crack</name></object>",
    )
    write_voc(folder / "b.xml", "b.jpg")
    write_voc(folder / "gone.xml", "gone.jpg")
    write_voc(folder / "nameless.xml", "")
    scan = scan_voc(folder)
    assert scan.format == "voc" and scan.names == [] and scan.missing == ["gone.jpg", "nameless.xml"]
    first, second = scan.images
    assert [(box.name, box.bbox) for box in first.boxes] == [
        ("Crack", (0.1, 0.1, 0.2, 0.2)),
        ("Free", (0.5, 0.2, 0.3, 0.4)),
    ]  # the size is the one of the image, not the <size> of the file
    assert first.refused == ["box_shape", "box_invalid", "box_invalid", "box_invalid", "box_invalid"]
    assert second.boxes == [] and second.refused == []  # listed with no object


def test_difficult_truncated_and_occluded_are_flags_of_the_box_and_counted_in_the_scan(folder):
    write_voc(
        folder / "a.xml",
        "a.jpg",
        box_object(extra="<difficult>1</difficult><truncated>0</truncated>")
        + box_object(extra="<difficult>1</difficult><truncated>1</truncated>")
        + box_object(extra="<difficult>0</difficult><occluded>1</occluded>")
        + box_object(corners=(1, 1, "x", 5), extra="<difficult>1</difficult>"),  # refused: not counted
    )
    scan = scan_voc(folder)
    assert [box.flags for box in scan.images[0].boxes] == [
        {"difficult"},
        {"difficult", "truncated"},
        {"occluded"},
    ]
    assert scan.flags == {"occluded": 1, "truncated": 1, "difficult": 2}
    write_voc(folder / "a.xml", "a.jpg", box_object())
    assert scan_voc(folder).flags == {}


def test_the_image_is_found_by_its_stem_when_the_file_names_another_one(folder):
    write_voc(folder / "a.xml", "other.jpg", box_object())
    write_voc(folder / "b.xml", "b.png", box_object())  # the extension is wrong
    write_voc(folder / "c.xml", "", box_object())
    scan = scan_voc(folder)
    assert [item.candidate.name for item in scan.images] == ["a.jpg", "b.jpg"]
    assert scan.missing == ["c.xml"]


def test_the_layout_with_annotations_and_jpegimages_side_by_side_is_read(tmp_path, make_image):
    make_image(tmp_path / "JPEGImages" / "a.jpg", seed=1, size=SIZE)
    make_image(tmp_path / "JPEGImages" / "sub" / "s.jpg", seed=2, size=SIZE)
    write_voc(tmp_path / "Annotations" / "a.xml", "a.jpg", box_object())
    write_voc(tmp_path / "Annotations" / "sub" / "s.xml", "s.jpg", box_object())
    scan = scan_voc(tmp_path / "Annotations")
    assert [item.candidate.name for item in scan.images] == ["a.jpg", "s.jpg"] and scan.missing == []


def test_the_images_folder_is_used_when_the_images_are_elsewhere(tmp_path, make_image):
    make_image(tmp_path / "pictures" / "a.jpg", seed=1, size=SIZE)
    write_voc(tmp_path / "xml" / "a.xml", "a.jpg", box_object())
    assert scan_voc(tmp_path / "xml").missing == ["a.jpg"]
    assert scan_voc(tmp_path / "xml", tmp_path / "pictures").images[0].candidate.name == "a.jpg"


def test_one_file_is_a_source_and_two_files_of_one_image_are_joined(folder):
    one = write_voc(folder / "a.xml", "a.jpg", box_object())
    assert len(scan_voc(one).images[0].boxes) == 1
    write_voc(folder / "a2.xml", "a.jpg", box_object("Free"))
    scan = scan_voc(folder)
    assert len(scan.images) == 1 and [box.name for box in scan.images[0].boxes] == ["Crack", "Free"]


def test_two_images_with_the_name_are_ambiguous_and_none_is_taken(folder, make_image):
    make_image(folder / "x" / "a.jpg", seed=5, size=SIZE)
    (folder / "a.jpg").unlink()
    make_image(folder / "y" / "a.jpg", seed=6, size=SIZE)
    write_voc(folder / "a.xml", "a.jpg", box_object())
    scan = scan_voc(folder)
    assert scan.images == [] and scan.ambiguous == ["a.jpg"]


def test_a_file_with_a_doctype_or_an_entity_is_refused(folder):
    bomb = (
        '<?xml version="1.0"?><!DOCTYPE annotation [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
        "<annotation><filename>a.jpg</filename><object><name>&b;</name></object></annotation>"
    )
    (folder / "bomb.xml").write_text(bomb, encoding="utf-8")
    with pytest.raises(BoxFileUnsafe):
        scan_voc(folder / "bomb.xml")
    with pytest.raises(BoxFileUnsafe):
        scan_voc(folder)  # one unsafe file refuses the whole folder
    padded = '<?xml version="1.0"?>' + "<!-- " + "x" * 200_000 + " -->" + bomb[bomb.index("<!DOCTYPE") :]
    (folder / "bomb.xml").write_text(padded, encoding="utf-8")
    with pytest.raises(BoxFileUnsafe):
        scan_voc(folder)


def test_a_file_that_is_not_voc_is_named_in_a_folder_and_refused_alone(folder):
    write_voc(folder / "a.xml", "a.jpg", box_object())
    (folder / "broken.xml").write_text("<annotation>", encoding="utf-8")
    (folder / "other.xml").write_text("<annotations/>", encoding="utf-8")
    scan = scan_voc(folder)
    assert scan.unreadable == ["broken.xml", "other.xml"] and len(scan.images) == 1
    with pytest.raises(BoxFileNotReadable):
        scan_voc(folder / "broken.xml")
    with pytest.raises(BoxFileNotReadable):
        scan_voc(folder / "other.xml")
    with pytest.raises(BoxFileNotReadable):
        scan_voc(folder / "missing.xml")


CLASSES = [
    ProjectClass("c001", "Crack", "#ff0000", "detection"),
    ProjectClass("c002", "A <b> & c", "#00ff00", "detection"),
]


def test_an_image_is_written_with_its_size_and_one_object_per_box_in_pixels():
    image = BoxImage("a.jpg", 100, 50, [(0, (0.1, 0.2, 0.3, 0.4)), (1, (0.5, 0.5, 0.25, 0.5))], True, False)
    text = voc_text(image, CLASSES)
    assert text is not None and text.startswith('<?xml version="1.0" encoding="utf-8"?>\n<annotation>')
    root = ElementTree.fromstring(text)
    assert root.findtext("filename") == "a.jpg"
    assert [root.findtext(f"size/{tag}") for tag in ("width", "height")] == ["100", "50"]
    first, second = root.findall("object")
    assert first.findtext("name") == "Crack" and second.findtext("name") == "A <b> & c"  # escaped, then read
    assert [first.findtext(f"bndbox/{tag}") for tag in ("xmin", "ymin", "xmax", "ymax")] == [
        "10",
        "10",
        "40",
        "30",
    ]
    assert first.findtext("difficult") == "0" and first.findtext("truncated") == "0"


def test_a_complete_image_with_no_box_has_a_file_with_no_object_and_an_unlabelled_one_has_none():
    assert (
        ElementTree.fromstring(voc_text(BoxImage("b.jpg", 10, 10, [], True, True), CLASSES) or "").findall(
            "object"
        )
        == []
    )
    assert voc_text(BoxImage("c.jpg", 10, 10, [], False, False), CLASSES) is None


def test_the_file_is_named_after_the_stem_in_the_annotations_folder():
    assert voc_path(BoxImage("a.b.jpg", 1, 1)).as_posix() == "annotations/a.b.xml"


def test_flags_are_written_as_truncated_difficult_and_occluded():
    image = BoxImage(
        "a.jpg",
        100,
        50,
        [(0, (0.1, 0.2, 0.3, 0.4)), (1, (0.5, 0.5, 0.25, 0.5))],
        True,
        False,
        [frozenset({"truncated", "occluded"}), frozenset({"difficult"})],
    )
    first, second = ElementTree.fromstring(voc_text(image, CLASSES) or "").findall("object")
    assert [first.findtext(tag) for tag in ("truncated", "difficult", "occluded")] == ["1", "0", "1"]
    assert [second.findtext(tag) for tag in ("truncated", "difficult", "occluded")] == ["0", "1", None]
