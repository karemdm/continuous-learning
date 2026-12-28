"""Tests of ``data/formats/box_scan.py``."""

from pathlib import Path

from continuous_learning.data.formats.box_scan import ImageIndex, annotation_roots, image_size, relative_box


def test_the_size_is_the_one_the_app_shows(tmp_path, make_image):
    photo = make_image(tmp_path / "a.jpg", seed=1, size=(60, 40))
    turned = make_image(tmp_path / "b.jpg", seed=2, size=(60, 40), orientation=6)
    text = tmp_path / "c.jpg"
    text.write_text("not an image", encoding="utf-8")
    assert image_size(photo) == (60, 40)
    assert image_size(turned) == (40, 60)  # EXIF orientation applied
    assert image_size(text) is None
    assert image_size(tmp_path / "gone.jpg") is None


def test_a_box_in_pixels_becomes_relative():
    assert relative_box(10, 5, 20, 10, (100, 50)) == (0.1, 0.1, 0.2, 0.2)


def test_an_image_is_found_by_path_under_images_or_by_its_file_name(tmp_path, make_image):
    make_image(tmp_path / "root.jpg", seed=1)
    make_image(tmp_path / "images" / "one.jpg", seed=2)
    make_image(tmp_path / "deep" / "er" / "two.jpg", seed=3)
    make_image(tmp_path / "deep" / "er" / "same.jpg", seed=4)
    make_image(tmp_path / "other" / "same.jpg", seed=5)
    index = ImageIndex([tmp_path, tmp_path])
    assert index.roots == [tmp_path]
    assert index.find("root.jpg") == tmp_path / "root.jpg"
    assert index.find("one.jpg") == tmp_path / "images" / "one.jpg"
    assert index.find("deep\\er\\two.jpg") == tmp_path / "deep" / "er" / "two.jpg"
    assert index.find("moved/two.jpg") == tmp_path / "deep" / "er" / "two.jpg"  # by file name alone
    assert index.find("ROOT.JPG") == tmp_path / "root.jpg" or index.find("ROOT.JPG") is None
    assert index.find("same.jpg") is None  # two images have the name: not guessed
    assert index.is_ambiguous("same.jpg") and index.is_ambiguous("x/same.jpg")
    assert (
        not index.is_ambiguous("nothing.jpg")
        and not index.is_ambiguous("root.jpg")
        and not index.is_ambiguous("")
    )
    assert index.find("") is None and index.find("./") is None
    assert index.find("nothing.jpg") is None


def test_an_image_is_never_looked_for_outside_the_roots(tmp_path, make_image):
    outside = make_image(tmp_path / "outside" / "secret.jpg", seed=1)
    root = tmp_path / "root"
    root.mkdir()
    index = ImageIndex([root])
    assert index.find("../outside/secret.jpg") is None
    assert index.find(str(outside)) is None


def test_a_name_on_a_drive_is_matched_only_by_its_file_name(tmp_path, make_image, monkeypatch):
    root = tmp_path / "root"
    inside = make_image(root / "sub" / "secret.jpg", seed=1)
    asked: list[Path] = []
    is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: asked.append(path) or is_file(path))
    index = ImageIndex([root])
    assert index.find("Z:sub/secret.jpg") == inside
    assert index.find("sub/Z:secret.jpg") == inside
    assert all(path.is_relative_to(root) for path in asked)


def test_a_name_with_other_case_gives_the_file_as_it_is_on_disk(tmp_path, make_image):
    make_image(tmp_path / "root.jpg", seed=1)
    found = ImageIndex([tmp_path]).find("ROOT.JPG")
    assert found is None or str(found) == str(tmp_path / "root.jpg")


def test_the_roots_of_an_annotation_file_include_an_images_folder_beside_its_folder(tmp_path):
    (tmp_path / "annotations").mkdir()
    file = tmp_path / "annotations" / "ann.json"
    typed = tmp_path / "typed"
    assert annotation_roots(file, None) == [tmp_path / "annotations"]
    (tmp_path / "images").mkdir()
    assert annotation_roots(file, typed) == [typed, tmp_path / "annotations", tmp_path / "images"]
