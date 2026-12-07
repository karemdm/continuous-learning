"""The data of the offline region evaluations (tools/eval_seg_data.py), with a fake encoder."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
for name in ("eval_data", "eval_seg_data"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
tool = sys.modules["eval_seg_data"]


def fake_encode(image):
    pixels = np.asarray(image.resize((8, 8)), dtype=np.float32) / 255.0
    return np.concatenate([pixels, 1.0 - pixels], axis=2)


def decode(path):
    with Image.open(path) as opened:
        return opened.convert("RGB")


def pairs_folder(root: Path) -> Path:
    for name in ("crack", "free"):
        (root / name).mkdir(parents=True)
    for number in range(3):
        pixels = np.full((32, 32, 3), 20, dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        pixels[:16, :16] = 230
        mask[:16, :16] = 255
        Image.fromarray(pixels).save(root / "crack" / f"{number}.jpg")
        Image.fromarray(mask).save(root / "crack" / f"{number}.png")
    Image.fromarray(np.full((32, 32, 3), 20, dtype=np.uint8)).save(root / "free" / "a.bmp")
    Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(root / "free" / "a_label.bmp")
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(root / "free" / "alone.jpg")
    return root


def test_read_pairs_keeps_images_with_a_mask_and_only_the_classes_a_mask_shows(tmp_path):
    classes, items = tool.read_pairs(pairs_folder(tmp_path / "pairs"), class_from_folder=True)
    assert classes == ["crack"]
    assert [item["id"] for item in items] == ["crack_0", "crack_1", "crack_2", "free_a"]
    single, _ = tool.read_pairs(tmp_path / "pairs", class_from_folder=False)
    assert single == [tool.SINGLE_CLASS]


def test_class_map_paints_masks_and_polygons_and_skips_an_unknown_class(tmp_path):
    _, items = tool.read_pairs(pairs_folder(tmp_path / "pairs"), class_from_folder=True)
    painted = tool.class_map_of(items[0], ["crack"], (32, 32))
    assert painted[:16, :16].min() == 1 and painted[16:, 16:].max() == 0
    assert tool.class_map_of(items[-1], ["crack"], (32, 32)).max() == 0
    polygon = {"polygons": [(1, [0, 0, 20, 0, 20, 20, 0, 20]), (1, [1, 1])]}
    assert tool.class_map_of(polygon, ["a"], (32, 32))[5, 5] == 1


def test_read_coco_gives_the_polygons_of_each_image(tmp_path):
    coco = {
        "images": [{"id": 1, "file_name": "x.png", "width": 32, "height": 32}],
        "categories": [{"id": 3, "name": "person"}],
        "annotations": [{"image_id": 1, "category_id": 3, "segmentation": [[0, 0, 10, 0, 10, 10]]}],
    }
    path = tmp_path / "coco.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    classes, items = tool.read_coco(path, tmp_path)
    assert classes == ["person"]
    assert items[0]["id"] == "x" and items[0]["polygons"] == [(1, [0, 0, 10, 0, 10, 10])]


def test_precompute_writes_each_image_once_and_load_reads_it_back(tmp_path):
    classes, items = tool.read_pairs(pairs_folder(tmp_path / "pairs"), class_from_folder=True)
    out = tmp_path / "out"
    assert tool.precompute(items, classes, out, fake_encode, decode) == 4
    assert tool.precompute(items, classes, out, fake_encode, decode) == 0
    data = tool.load(out)
    assert data.classes == ["crack"] and len(data.images) == 4
    first = data.images[0]
    assert first.tokens.shape == (64, 6) and first.fractions.shape == (64, 2)
    assert first.has_regions and not data.images[-1].has_regions
    assert first.truth[0] == 1 and first.truth[-1] == 0


def test_learn_answer_and_miou_on_separable_patches(tmp_path):
    classes, items = tool.read_pairs(pairs_folder(tmp_path / "pairs"), class_from_folder=True)
    tool.precompute(items, classes, tmp_path / "out", fake_encode, decode)
    data = tool.load(tmp_path / "out")
    assert tool.learn(data, [3]) is None  # no class in the labels
    head = tool.learn(data, [0, 1, 3])
    matrices = tool.reference_matrices(head, data, [2])
    assert matrices.shape == (1, 2, 2)
    assert tool.miou_of(matrices.sum(axis=0)) > 0.9
    assert not tool.reference_matrices(None, data, [2])[0][:, 1].any()
    with_negatives = tool.learn(data, [0, 1], [(3, np.arange(4))])
    assert with_negatives is not None
    assert tool.reference_matrices(head, data, []).shape == (0, 2, 2)


def test_answer_confusion_and_miou_follow_the_rules_of_the_app():
    probs = np.array([[0.9, 0.2], [0.4, 0.3], [0.1, 0.7]], dtype=np.float32)
    assert tool.answer(probs).tolist() == [1, 0, 2]
    matrix = tool.confusion(np.array([1, 0, 0]), np.array([1, 0, 2]), 3)
    assert matrix[1, 1] == 1 and matrix[0, 2] == 1
    assert tool.miou_of(matrix) == 0.5  # class 1 IoU 1, class 2 IoU 0
    assert tool.miou_of(np.zeros((3, 3), np.int64)) == 0.0


def test_split_images_keeps_a_share_as_the_reference():
    reference, pool = tool.split_images(10, 0)
    assert len(reference) == 3 and len(pool) == 7
    assert not set(reference.tolist()) & set(pool.tolist())
