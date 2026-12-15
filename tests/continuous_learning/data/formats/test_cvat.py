"""Tests of ``data/formats/cvat.py``."""

import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable, BoxFileUnsafe, BoxFileUnsupported
from continuous_learning.data.formats.cvat import scan_cvat, scan_cvat_shapes
from continuous_learning.data.formats.shape_scan import CVAT_MASK, RINGS, SHAPE_INVALID, SHAPE_KIND

SIZE = (100, 50)


LABELS = "<label><name>Crack</name></label><label><name>Free</name></label>"


META = f"<meta><task><name>my task</name><labels>{LABELS}</labels></task></meta>"


def write_xml(path, body, meta=META):
    path.write_text(
        f'<?xml version="1.0" encoding="utf-8"?><annotations>{meta}{body}</annotations>',
        encoding="utf-8",
    )
    return path


@pytest.fixture
def folder(tmp_path, make_image):
    for number, name in enumerate(("a.jpg", "b.jpg"), start=1):
        make_image(tmp_path / name, seed=number, size=SIZE)
    return tmp_path


def test_a_cvat_file_gives_the_boxes_the_shapes_it_refuses_and_the_images_not_found(folder):
    file = write_xml(
        folder / "annotations.xml",
        '<image id="0" name="a.jpg" width="1" height="1">'
        '<box label="Crack" occluded="0" xtl="10" ytl="5" xbr="30" ybr="15"/>'
        '<box label="Free" xtl="50" ytl="10" xbr="80" ybr="30"/>'
        '<polygon label="Crack" points="1,1;2,2;3,1"/>'
        '<tag label="Crack"/>'
        '<box label="Crack" xtl="a" ytl="5" xbr="30" ybr="15"/>'
        '<box label="Crack" xtl="1" ytl="5" xbr="inf" ybr="15"/>'
        '<box label="" xtl="1" ytl="5" xbr="30" ybr="15"/>'
        '<box label="Crack" ytl="5" xbr="30" ybr="15"/></image>'
        '<image id="1" name="b.jpg"/>'
        '<image id="2" name="gone.jpg"/>'
        '<image id="3"/>',
    )
    scan = scan_cvat(file)
    assert scan.format == "cvat" and scan.names == ["Crack", "Free"] and scan.missing == ["gone.jpg", ""]
    first, second = scan.images
    assert [(box.name, box.bbox) for box in first.boxes] == [
        ("Crack", (0.1, 0.1, 0.2, 0.2)),
        ("Free", (0.5, 0.2, 0.3, 0.4)),
    ]
    assert first.refused == ["box_shape", "box_invalid", "box_invalid", "box_invalid", "box_invalid"]
    assert second.boxes == []  # listed with no shape


def test_the_images_folder_is_used_when_the_images_are_not_next_to_the_file(tmp_path, make_image):
    make_image(tmp_path / "pictures" / "sub" / "a.jpg", seed=1, size=SIZE)
    (tmp_path / "xml").mkdir()
    file = write_xml(tmp_path / "xml" / "set.xml", '<image id="0" name="sub/a.jpg"/>')
    assert scan_cvat(file).missing == ["sub/a.jpg"]
    assert scan_cvat(file, tmp_path / "pictures").images[0].candidate.name == "a.jpg"


def test_a_file_with_a_doctype_or_an_entity_is_refused(folder):
    bomb = (
        '<?xml version="1.0"?><!DOCTYPE annotations [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
        '<annotations><image id="0" name="a.jpg">'
        '<box label="&b;" xtl="1" ytl="1" xbr="5" ybr="5"/></image></annotations>'
    )
    (folder / "bomb.xml").write_text(bomb, encoding="utf-8")
    with pytest.raises(BoxFileUnsafe):
        scan_cvat(folder / "bomb.xml")
    padded = '<?xml version="1.0"?>' + "<!-- " + "x" * 200_000 + " -->" + bomb[bomb.index("<!DOCTYPE") :]
    (folder / "padded.xml").write_text(padded, encoding="utf-8")
    with pytest.raises(BoxFileUnsafe):
        scan_cvat(folder / "padded.xml")


def test_a_file_that_is_not_cvat_for_images_is_refused(folder):
    with pytest.raises(BoxFileUnsupported):
        scan_cvat(write_xml(folder / "video.xml", '<track id="0" label="Crack"><box frame="0"/></track>'))
    (folder / "other.xml").write_text("<root/>", encoding="utf-8")
    with pytest.raises(BoxFileUnsupported):
        scan_cvat(folder / "other.xml")
    (folder / "broken.xml").write_text("<annotations>", encoding="utf-8")
    with pytest.raises(BoxFileNotReadable):
        scan_cvat(folder / "broken.xml")
    with pytest.raises(BoxFileNotReadable):
        scan_cvat(folder / "missing.xml")


def test_occluded_and_the_attributes_named_like_a_flag_are_the_flags_of_a_box(folder):
    file = write_xml(
        folder / "annotations.xml",
        '<image id="0" name="a.jpg" width="1" height="1">'
        '<box label="Crack" occluded="1" xtl="10" ytl="5" xbr="30" ybr="15"/>'
        '<box label="Crack" occluded="0" xtl="10" ytl="5" xbr="30" ybr="15">'
        '<attribute name="truncated">true</attribute><attribute name="difficult">false</attribute>'
        '<attribute name="other">true</attribute></box></image>',
    )
    scan = scan_cvat(file)
    assert [box.flags for box in scan.images[0].boxes] == [{"occluded"}, {"truncated"}]


SHAPE_LABELS = "<label><name>Cell</name></label><label><name>Dust</name></label>"


SHAPE_META = f"<meta><task><labels>{SHAPE_LABELS}</labels></task></meta>"


def write_shapes(path, body):
    text = f'<?xml version="1.0"?><annotations><version>1.1</version>{SHAPE_META}{body}</annotations>'
    path.write_text(text, encoding="utf-8")
    return path


def test_polygons_and_masks_are_read_in_z_order_then_document_order(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", size=SIZE)
    body = (
        '<image id="0" name="a.jpg" width="100" height="50">'
        '<polygon label="Dust" points="10,10;30,10;30,30" z_order="1"/>'
        '<mask label="Cell" rle="0, 4" left="1" top="2" width="2" height="2" z_order="0"/>'
        '<polygon label="Cell" points="0,0;5,0;5,5" z_order="x"/>'
        '<box label="Cell" xtl="1" ytl="1" xbr="2" ybr="2"/>'
        '<polygon label="" points="0,0;5,0;5,5"/>'
        '<polygon label="Cell" points="0,0;5,x;5,5"/>'
        '<mask label="Cell" rle="0, -1" left="1" top="2" width="2" height="2"/>'
        '<mask label="Cell" left="1"/>'
        '<tag label="Cell"/>'
        "</image>"
        '<image id="1" name="gone.jpg"/>'
    )
    scan = scan_cvat_shapes(write_shapes(tmp_path / "a.xml", body))
    assert scan.names == ["Cell", "Dust"] and scan.missing == ["gone.jpg"]
    (entry,) = scan.images
    assert [(shape.name, shape.kind) for shape in entry.shapes] == [
        ("Cell", CVAT_MASK),
        ("Cell", RINGS),
        ("Dust", RINGS),
    ]
    assert entry.shapes[0].data == ((0, 4), 1, 2, 2, 2)
    assert entry.refused == [SHAPE_KIND, SHAPE_INVALID, SHAPE_INVALID, SHAPE_INVALID, SHAPE_INVALID]


def test_a_file_that_is_not_cvat_for_images_is_refused_for_shapes(tmp_path):
    with pytest.raises(BoxFileNotReadable):
        scan_cvat_shapes(write_shapes(tmp_path / "bad.xml", "<image"))
    other = tmp_path / "other.xml"
    other.write_text("<root/>", encoding="utf-8")
    with pytest.raises(BoxFileUnsupported):
        scan_cvat_shapes(other)
    with pytest.raises(BoxFileUnsupported):
        scan_cvat_shapes(write_shapes(tmp_path / "video.xml", '<track id="0"/>'))


def test_a_polygon_keeps_occluded_and_the_attributes_named_like_a_flag(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", size=SIZE)
    body = (
        '<image id="0" name="a.jpg" width="100" height="50">'
        '<polygon label="Cell" occluded="1" points="10,10;30,10;30,30">'
        '<attribute name="difficult">true</attribute></polygon></image>'
    )
    scan = scan_cvat_shapes(write_shapes(tmp_path / "a.xml", body))
    assert scan.images[0].shapes[0].flags == {"occluded", "difficult"}
