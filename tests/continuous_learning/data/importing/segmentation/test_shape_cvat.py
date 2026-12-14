import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable, BoxFileUnsupported
from continuous_learning.data.importing.segmentation.shape_cvat import scan_cvat_shapes
from continuous_learning.data.importing.segmentation.shape_scan import (
    CVAT_MASK,
    RINGS,
    SHAPE_INVALID,
    SHAPE_KIND,
)

SIZE = (100, 50)
LABELS = "<label><name>Cell</name></label><label><name>Dust</name></label>"
META = f"<meta><task><labels>{LABELS}</labels></task></meta>"


def write(path, body):
    text = f'<?xml version="1.0"?><annotations><version>1.1</version>{META}{body}</annotations>'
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
    scan = scan_cvat_shapes(write(tmp_path / "a.xml", body))
    assert scan.names == ["Cell", "Dust"] and scan.missing == ["gone.jpg"]
    (entry,) = scan.images
    assert [(shape.name, shape.kind) for shape in entry.shapes] == [
        ("Cell", CVAT_MASK),
        ("Cell", RINGS),
        ("Dust", RINGS),
    ]
    assert entry.shapes[0].data == ((0, 4), 1, 2, 2, 2)
    assert entry.refused == [SHAPE_KIND, SHAPE_INVALID, SHAPE_INVALID, SHAPE_INVALID, SHAPE_INVALID]


def test_a_file_that_is_not_cvat_for_images_is_refused(tmp_path):
    with pytest.raises(BoxFileNotReadable):
        scan_cvat_shapes(write(tmp_path / "bad.xml", "<image"))
    other = tmp_path / "other.xml"
    other.write_text("<root/>", encoding="utf-8")
    with pytest.raises(BoxFileUnsupported):
        scan_cvat_shapes(other)
    with pytest.raises(BoxFileUnsupported):
        scan_cvat_shapes(write(tmp_path / "video.xml", '<track id="0"/>'))


def test_a_polygon_keeps_occluded_and_the_attributes_named_like_a_flag(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", size=SIZE)
    body = (
        '<image id="0" name="a.jpg" width="100" height="50">'
        '<polygon label="Cell" occluded="1" points="10,10;30,10;30,30">'
        '<attribute name="difficult">true</attribute></polygon></image>'
    )
    scan = scan_cvat_shapes(write(tmp_path / "a.xml", body))
    assert scan.images[0].shapes[0].flags == {"occluded", "difficult"}
