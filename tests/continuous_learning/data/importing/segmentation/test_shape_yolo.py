from continuous_learning.data.importing.segmentation.shape_scan import RINGS, SHAPE_INVALID, SHAPE_KIND
from continuous_learning.data.importing.segmentation.shape_yolo import parse_seg_line, scan_yolo_shapes

SIZE = (100, 50)


def test_a_line_is_a_polygon_a_box_or_invalid():
    made = parse_seg_line("1 0.1 0.1 0.5 0.1 0.5 0.5", ["Cell", "Dust"], 3)
    assert made.name == "Dust" and made.kind == RINGS and made.order == (3.0,)
    assert made.data == (((0.1, 0.1), (0.5, 0.1), (0.5, 0.5)),)
    assert parse_seg_line("7 0.1 0.1 0.5 0.1 0.5 0.5", ["Cell"], 0).name == "7"
    assert parse_seg_line("0 0.5 0.5 0.2 0.2", [], 0) == SHAPE_KIND
    assert parse_seg_line("0 0.5 0.5 0.2 0.2 0.9", [], 0) == SHAPE_KIND
    assert parse_seg_line("x 0.1 0.1 0.5 0.1 0.5 0.5", [], 0) == SHAPE_INVALID
    assert parse_seg_line("0 0.1 0.1 0.5 0.1 0.5 0.5 0.7", [], 0) == SHAPE_INVALID
    assert parse_seg_line("0 0.1 0.1 0.5 0.1 0.5 y", [], 0) == SHAPE_INVALID


def test_a_folder_gives_the_images_with_a_label_file(tmp_path, make_image):
    root = tmp_path / "set"
    for number, name in enumerate("abc"):
        make_image(root / "images" / f"{name}.jpg", seed=number, size=SIZE)
    (root / "labels").mkdir()
    (root / "labels" / "a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "labels" / "b.txt").write_text("", encoding="utf-8")
    (root / "labels" / "z.txt").write_text("", encoding="utf-8")
    (root / "classes.txt").write_text("Cell\n", encoding="utf-8")
    scan = scan_yolo_shapes(root)
    assert scan.format == "yolo" and scan.names == ["Cell"] and scan.unlisted == 1 and scan.orphans == 1
    a, b = scan.images
    assert [shape.name for shape in a.shapes] == ["Cell"] and a.refused == [SHAPE_KIND]
    assert b.shapes == [] and b.size == SIZE
