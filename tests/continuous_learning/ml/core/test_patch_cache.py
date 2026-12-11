import os

from continuous_learning.ml.core import patch_cache


def test_the_folder_is_named_after_the_backbone_and_the_size_only_when_asked(tmp_path):
    component = {"id": "dinov2", "variant": "vits14"}
    assert patch_cache.patch_cache_folder(tmp_path, {"keep_patches": False}, component) is None
    assert patch_cache.patch_cache_folder(tmp_path, {"keep_patches": True}, {}) is None
    found = patch_cache.patch_cache_folder(tmp_path, {"keep_patches": True, "resolution": 672}, component)
    assert found == tmp_path / "cache" / "embeddings" / "patches" / "dinov2-vits14-672"


def write(folder, name, size, age):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.npz"
    path.write_bytes(b"x" * size)
    os.utime(path, (age, age))
    return path


def test_the_least_recently_used_files_go_first_and_the_support_stays(tmp_path):
    folder = tmp_path / patch_cache.PATCHES_FOLDER / "dinov2-vits14-448"
    oldest = write(folder, "a", 100, 1_000)
    kept = write(folder, "b", 100, 2_000)
    middle = write(folder, "c", 100, 3_000)
    newest = write(folder / ".." / "dinov2-vitb14-448", "d", 100, 4_000)
    assert patch_cache.enforce_ceiling(tmp_path, keep=["b"], ceiling=250) == 2
    assert not oldest.exists() and kept.exists() and not middle.exists() and newest.exists()


def test_a_folder_under_its_ceiling_or_missing_is_left_alone(tmp_path):
    assert patch_cache.enforce_ceiling(tmp_path) == 0
    folder = tmp_path / patch_cache.PATCHES_FOLDER / "x"
    write(folder, "a", 10, 1_000)
    assert patch_cache.enforce_ceiling(tmp_path, ceiling=100) == 0
    assert (folder / "a.npz").exists()


def test_dropping_the_patches_of_some_images_leaves_the_others(tmp_path):
    first = tmp_path / patch_cache.PATCHES_FOLDER / "dinov2-vits14-448"
    second = tmp_path / patch_cache.PATCHES_FOLDER / "dinov2-vitb14-448"
    gone_one, kept_one = write(first, "a", 10, 1_000), write(first, "b", 10, 1_000)
    gone_two = write(second, "a", 10, 1_000)
    assert patch_cache.drop_patches(tmp_path, ["a", "z"]) == 2
    assert not gone_one.exists() and not gone_two.exists() and kept_one.exists()
    assert patch_cache.drop_patches(tmp_path / "missing", ["a"]) == 0
