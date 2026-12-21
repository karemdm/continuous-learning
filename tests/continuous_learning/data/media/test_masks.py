import io

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.data.media import masks as module
from continuous_learning.data.media.masks import MAX_VALUES, Pairs, confirm_pairs, find_pairs, read_mask

SIZE = (64, 48)


def save(path, mode, values=(0, 255), size=SIZE, fmt=None):
    """Write an image of the mode whose pixels use the given values (cycling), and return the path."""
    count = size[0] * size[1]
    data = np.resize(np.array(values, dtype=np.uint8), count).reshape(size[1], size[0])
    if mode == "RGB":
        data = np.stack([data] * 3, axis=-1)
    image = Image.fromarray(data)
    if mode == "P":
        image = image.convert("P")
    elif mode == "1":
        image = image.convert("1")
    image.save(path, fmt)
    return path


def test_same_base_name_pairs_in_the_same_folder():
    pairs = find_pairs([("d", "a.jpg"), ("d", "a.png"), ("d", "b.jpg")])
    assert pairs == Pairs({1: 0}, frozenset())
    assert pairs.of_image() == {0: [1]}


def test_names_are_compared_ignoring_case_and_never_across_folders():
    assert find_pairs([("d", "A.JPG"), ("d", "a.PNG")]).masks == {1: 0}
    assert find_pairs([("d", "a.jpg"), ("e", "a.png")]).masks == {}


def test_two_files_that_both_have_a_mask_extension_are_not_paired_by_name():
    assert find_pairs([("d", "a.png"), ("d", "a.tif")]).masks == {}


@pytest.mark.parametrize("ending", ["_mask", "-mask", "_gt", "-gt", "_MASK"])
def test_suffix_pairs_with_any_image_extension(ending):
    assert find_pairs([("d", "a.png"), ("d", f"a{ending}.png")]).masks == {1: 0}


def test_suffix_alone_or_without_its_image_is_not_a_pair():
    assert find_pairs([("d", "_mask.png"), ("d", "x.jpg")]).masks == {}
    assert find_pairs([("d", "a_mask.png"), ("d", "b.jpg")]).masks == {}


def test_a_mask_found_by_the_same_name_is_never_the_image_of_a_suffix_mask():
    pairs = find_pairs([("d", "a.jpg"), ("d", "a.png"), ("d", "a_mask.png")])
    assert pairs.masks == {1: 0, 2: 0}


def test_masks_folder_pairs_with_the_parallel_images_folder():
    files = [("s/images", "a.jpg"), ("s/images/sub", "b.jpg"), ("s/masks", "a.png"), ("s/masks/sub", "b.png")]
    assert find_pairs(files).masks == {2: 0, 3: 1}
    assert find_pairs([("s/Imgs", "a.jpg"), ("s/Mask", "a.png")]).masks == {1: 0}


def test_masks_folder_without_a_matching_image_is_not_a_pair():
    assert find_pairs([("s/photos", "a.jpg"), ("s/masks", "a.png")]).masks == {}
    assert find_pairs([("s/images", "b.jpg"), ("s/masks", "a.png")]).masks == {}


def test_a_ground_truth_tree_pairs_with_the_defect_folders_as_in_mvtec_ad():
    files = [
        ("cap/scratch", "000.png"),
        ("cap/spot", "000.png"),
        ("cap/ground_truth/scratch", "000_mask.png"),
        ("cap/Ground_Truth/spot", "000_mask.png"),
        ("cap/good", "000.png"),
    ]
    assert find_pairs(files).masks == {2: 0, 3: 1}


def test_a_ground_truth_mask_with_the_name_of_its_image_pairs_and_one_without_an_image_does_not():
    assert find_pairs([("c/a", "x.jpg"), ("c/ground_truth/a", "x.png")]).masks == {1: 0}
    assert find_pairs([("c/a", "y.png"), ("c/ground_truth/b", "y_mask.png")]).masks == {}
    assert find_pairs([("c/ground_truth/a", "x_mask.png")]).masks == {}


def test_a_mask_with_several_candidate_images_is_ambiguous():
    pairs = find_pairs([("d", "a.jpg"), ("d", "a.webp"), ("d", "a.png")])
    assert pairs.masks == {} and pairs.ambiguous == {2}


def test_other_extensions_are_never_masks():
    assert find_pairs([("d", "a.jpg"), ("d", "a.webp")]).masks == {}
    assert find_pairs([]).masks == {}


def test_a_bmp_and_the_label_endings_of_kolektor_are_masks_by_name():
    assert find_pairs([("d", "Part0.jpg"), ("d", "Part0.bmp")]).masks == {1: 0}
    assert find_pairs([("d", "Part0.jpg"), ("d", "Part0_label.bmp")]).masks == {1: 0}
    assert find_pairs([("d", "a.jpg"), ("d", "a-segmentation.png")]).masks == {1: 0}
    assert find_pairs([("d", "a.jpg"), ("d", "a_label.png"), ("d", "_label.png")]).masks == {1: 0}


def test_a_bmp_mask_is_read_for_storing_as_a_png(tmp_path):
    bmp = save(tmp_path / "m.bmp", "L", fmt="BMP")
    assert read_mask(bmp, *SIZE) == ".png"


@pytest.mark.parametrize("mode", ["L", "1", "P", "RGB"])
def test_binary_masks_of_any_mode_are_accepted(tmp_path, mode):
    path = save(tmp_path / "m.png", mode)
    assert read_mask(path, *SIZE) == ".png"


def test_a_few_class_values_are_accepted_and_too_many_are_not(tmp_path):
    few = save(tmp_path / "few.png", "L", values=range(MAX_VALUES))
    many = save(tmp_path / "many.png", "L", values=range(MAX_VALUES + 1))
    assert read_mask(few, *SIZE) == ".png"
    assert read_mask(many, *SIZE) is None


def test_a_single_value_mask_is_accepted(tmp_path):
    assert read_mask(save(tmp_path / "black.png", "L", values=(0,)), *SIZE) == ".png"


def test_a_photograph_is_not_a_mask(tmp_path):
    noise = np.random.default_rng(1).integers(0, 256, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
    path = tmp_path / "photo.png"
    Image.fromarray(noise).save(path)
    assert read_mask(path, *SIZE) is None


def test_another_size_is_not_a_mask(tmp_path):
    path = save(tmp_path / "m.png", "L")
    assert read_mask(path, SIZE[0] + 1, SIZE[1]) is None


def test_tiff_is_kept_as_tiff_and_wide_modes_are_counted(tmp_path):
    tiff = save(tmp_path / "m.tif", "L", fmt="TIFF")
    assert read_mask(tiff, *SIZE) == ".tiff"
    wide = np.resize(np.array([0, 1000, 65535], dtype=np.uint16), SIZE[0] * SIZE[1]).reshape(SIZE[1], SIZE[0])
    path = tmp_path / "wide.png"
    Image.fromarray(wide).save(path)
    assert read_mask(path, *SIZE) == ".png"
    many = np.arange(SIZE[0] * SIZE[1], dtype=np.uint16).reshape(SIZE[1], SIZE[0])
    Image.fromarray(many).save(tmp_path / "ramp.png")
    assert read_mask(tmp_path / "ramp.png", *SIZE) is None


def test_other_formats_and_modes_and_broken_files_are_not_masks(tmp_path):
    jpeg = save(tmp_path / "m.jpg", "L")
    assert read_mask(jpeg, *SIZE) is None
    cmyk = tmp_path / "c.tif"
    Image.new("CMYK", SIZE).save(cmyk)
    assert read_mask(cmyk, *SIZE) is None
    broken = tmp_path / "b.png"
    broken.write_bytes(b"not an image")
    assert read_mask(broken, *SIZE) is None
    assert read_mask(tmp_path / "missing.png", *SIZE) is None


def noisy(path, share, mode="L"):
    """A 0/255 mask where ``share`` of the pixels hold other values (the edges of a resized mask)."""
    data = np.resize(np.array([0, 255], dtype=np.uint8), SIZE[0] * SIZE[1])
    other = int(len(data) * share)
    data[:other] = np.arange(other, dtype=np.uint8) % 200 + 20
    image = Image.fromarray(data.reshape(SIZE[1], SIZE[0]))
    if mode == "RGB":
        image = image.convert("RGB")
    image.save(path)
    return path


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_a_binary_mask_with_smoothed_edges_is_accepted(tmp_path, mode):
    assert read_mask(noisy(tmp_path / "m.png", 0.03, mode), *SIZE) == ".png"


def test_many_values_with_no_dominant_pair_is_not_a_mask(tmp_path):
    assert read_mask(noisy(tmp_path / "m.png", 0.2), *SIZE) is None


def noise(path, size=SIZE):
    """Write a picture with thousands of values (a photograph, not a mask) and return the path."""
    data = np.random.default_rng(7).integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(data).save(path)
    return path


def test_confirm_pairs_drops_a_name_match_that_is_a_picture_not_a_mask(tmp_path):
    photo = tmp_path / "a.jpg"
    Image.new("RGB", SIZE, (10, 20, 30)).save(photo)
    mask = save(tmp_path / "a.png", "L")
    other = tmp_path / "b.jpg"
    Image.new("RGB", SIZE, (30, 20, 10)).save(other)
    figure = noise(tmp_path / "b.png")
    paths = [photo, mask, other, figure]
    pairs = find_pairs([(str(tmp_path), path.name) for path in paths])
    assert pairs.masks == {1: 0, 3: 2}  # by name alone both look like masks
    kept, dropped = confirm_pairs(pairs, paths)
    assert kept.masks == {1: 0} and dropped == 1
    assert kept.ambiguous == pairs.ambiguous


def test_confirm_pairs_drops_a_mask_of_another_size_or_a_missing_file(tmp_path):
    photo = tmp_path / "a.jpg"
    Image.new("RGB", SIZE, (10, 20, 30)).save(photo)
    small = save(tmp_path / "a.png", "L", size=(10, 10))
    paths = [photo, small]
    kept, dropped = confirm_pairs(Pairs({1: 0}), paths)
    assert kept.masks == {} and dropped == 1
    gone = [photo, tmp_path / "nope.png"]
    assert confirm_pairs(Pairs({1: 0}), gone) == (Pairs(), 1)
    broken = tmp_path / "x.jpg"
    broken.write_bytes(b"not an image")
    again = save(tmp_path / "x.png", "L")
    assert confirm_pairs(Pairs({1: 0}), [broken, again]) == (Pairs(), 1)


def test_the_content_check_is_remembered_until_a_file_changes(tmp_path, monkeypatch):
    photo = tmp_path / "a.jpg"
    Image.new("RGB", SIZE, (10, 20, 30)).save(photo)
    mask = save(tmp_path / "a.png", "L")
    calls = []
    real = module.read_mask
    monkeypatch.setattr(module, "read_mask", lambda *args: calls.append(args) or real(*args))
    module._is_mask_of.cache_clear()
    for _ in range(3):
        assert confirm_pairs(Pairs({1: 0}), [photo, mask])[1] == 0
    assert len(calls) == 1
    noise(mask)  # the mask file changes: it is looked at again
    assert confirm_pairs(Pairs({1: 0}), [photo, mask])[1] == 1
    assert len(calls) == 2


@pytest.mark.parametrize("mode", ["L", "RGB", "P", "1"])
def test_the_region_overlay_marks_every_pixel_that_is_not_zero(tmp_path, mode):
    path = save(tmp_path / "m.png", mode, values=(0, 255))
    overlay = Image.open(io.BytesIO(module.region_overlay(path, (1, 2, 3)))).convert("RGBA")
    pixels = np.asarray(overlay)
    assert overlay.size == SIZE
    marked = pixels[..., 3] == module.REGION_FILL_ALPHA
    assert 0 < marked.sum() < marked.size  # half of the pixels
    assert (pixels[..., :3] == (1, 2, 3)).all()  # the others are all on the outline


def test_the_region_overlay_tints_a_thin_defect_and_draws_its_outline_outside_it(tmp_path):
    mask = np.zeros((60, 100), dtype=np.uint8)
    mask[30, 10:90] = 255  # a crack one pixel thin
    path = tmp_path / "crack.png"
    Image.fromarray(mask).save(path)
    alpha = np.asarray(Image.open(io.BytesIO(module.region_overlay(path, (1, 2, 3)))))[..., 3]
    assert (alpha[30, 10:90] == module.REGION_FILL_ALPHA).all()  # the crack shows through a light tint
    assert (alpha[28:30, 10:90] == 255).all() and (alpha[31:33, 10:90] == 255).all()  # 2 pixels on each side
    assert not alpha[:27].any() and not alpha[34:].any()


def test_a_region_grows_by_a_square_of_its_radius():
    marked = np.zeros((7, 7), dtype=bool)
    marked[3, 3] = True
    grown = module.grow_region(marked, 2)
    assert grown[1:6, 1:6].all() and grown.sum() == 25
    assert not marked[1, 1]  # the mask itself is left as it was


def test_the_region_overlay_ignores_the_alpha_channel_and_refuses_a_broken_file(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGBA", SIZE, (0, 0, 0, 255)).save(path)  # black and opaque: nothing is marked
    assert not np.asarray(Image.open(io.BytesIO(module.region_overlay(path, (1, 2, 3)))))[..., 3].any()
    broken = tmp_path / "b.png"
    broken.write_bytes(b"not an image")
    with pytest.raises(ImageRefused):
        module.region_overlay(broken, (1, 2, 3))
