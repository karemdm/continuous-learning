from xml.etree import ElementTree

from continuous_learning.data.formats.box_voc import voc_path, voc_text
from continuous_learning.data.formats.boxes import BoxImage
from continuous_learning.projects.project_models import ProjectClass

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
