from continuous_learning.ml.versions import export_description as ed

DINO = {"size": 448, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "interpolation": "bicubic"}


def region_card(**params):
    return {
        "number": 3,
        "type": "segmentation",
        "family": "sem-memory-dense",
        "classes": ["c1", "c2"],
        "params": {"resolution": 448, "head": "mlp", **params},
        "artefact": {"kind": "head", "files": ["weights/head.npz"]},
    }


def test_a_version_of_regions_says_how_to_read_its_planes():
    card = region_card(region_threshold=0.4, class_thresholds={"c2": 0.6}, refine_edges=True)
    check = {
        "classes": ["c1", "c2"],
        "size": 448,
        "grid": [32, 32],
        "opset": 17,
        "check": "passed",
        "check_reason": "",
        "max_difference": 1e-4,
    }
    described = ed.region_description(card, {"c1": "Rust"}, DINO, check)
    assert described["format_version"] == ed.FORMAT_VERSION and described["file"] == "model.onnx"
    assert described["input"] == {"name": "image", "shape": ["batch", 3, 448, 448], "dtype": "float32"}
    assert described["outputs"][0]["name"] == "probs" and described["outputs"][0]["shape"] == [
        "batch",
        2,
        32,
        32,
    ]
    assert [item["name"] for item in described["classes"]] == ["Rust", "c2"]
    assert described["head"] == "mlp" and described["opset"] == 17
    assert (
        described["preprocessing"]["mean"] == DINO["mean"]
        and "bicubic" in described["preprocessing"]["resize"]
    )
    post = described["postprocessing"]
    assert (post["region_threshold"], post["class_thresholds"]) == (0.4, {"c2": 0.6})
    assert post["refine_edges"] == {"version": True, "in_file": False}
    assert described["check"] == {"status": "passed", "reason": "", "max_difference": 1e-4}
    assert described["card"] is card


def test_a_region_description_without_the_answer_of_the_worker_falls_back_on_the_card():
    described = ed.region_description(region_card(resolution=672), {}, DINO, {"check": "skipped"})
    assert described["input"]["shape"] == ["batch", 3, 672, 672]
    assert [item["id"] for item in described["classes"]] == ["c1", "c2"]
    assert described["postprocessing"]["region_threshold"] == 0.5
    assert described["postprocessing"]["refine_edges"]["version"] is False


def test_a_fine_tuned_classifier_says_its_logits_and_preprocessing():
    component = {"size": 224, "mean": [0.5] * 3, "std": [0.25] * 3}
    card = {"classes": ["a", "b"], "number": 1}
    described = ed.model_description(card, {"a": "Cat"}, component, {"check": "passed", "opset": 17})
    assert described["outputs"] == [{"name": "logits", "shape": ["batch", 2], "then": "softmax"}]
    assert described["input"]["shape"] == ["batch", 3, 224, 224]
    assert [item["name"] for item in described["classes"]] == ["Cat", "b"]


RESNET = {
    "size": 448,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "interpolation": "bicubic",
}


def unet_card(**params):
    return {
        "number": 5,
        "type": "segmentation",
        "family": "sem-finetune-unet",
        "approach": "finetune",
        "classes": ["c1", "c2", "c3"],
        "params": {"resolution": 384, "tile_size": 0, **params},
        "artefact": {"kind": "weights", "files": ["weights/model.json", "weights/model.safetensors"]},
    }


def test_a_fine_tuned_version_of_regions_says_its_planes_start_with_the_background():
    card = unet_card(region_threshold=0.6)
    check = {
        "size": 384,
        "tiles": None,
        "opset": 17,
        "check": "passed",
        "check_reason": "",
        "max_difference": 2e-6,
    }
    described = ed.finetuned_region_description(card, {"c2": "Rust"}, RESNET, check)
    assert described["format_version"] == ed.FORMAT_VERSION and described["file"] == "model.onnx"
    assert described["input"] == {"name": "image", "shape": ["batch", 3, 384, 384], "dtype": "float32"}
    assert described["outputs"][0]["name"] == "probs" and described["outputs"][0]["shape"] == [
        "batch",
        4,
        384,
        384,
    ]
    assert "plane 0 is the background and plane i + 1 the class i" in described["outputs"][0]["meaning"]
    assert [item["id"] for item in described["classes"]] == ["c1", "c2", "c3"]
    assert described["classes"][1]["name"] == "Rust"
    preprocessing = described["preprocessing"]
    assert (
        preprocessing["resize"] == ed.SQUASH and "bicubic" not in preprocessing["resize"]
    )  # the worker's own
    assert (preprocessing["size"], preprocessing["mean"], preprocessing["std"]) == (
        384,
        RESNET["mean"],
        RESNET["std"],
    )
    assert described["tiles"] is None
    post = described["postprocessing"]
    assert post["resize"] == ed.STRETCH and post["class"] == ed.PIXEL_CLASS
    assert (post["region_threshold"], post["class_thresholds"]) == (0.6, {})
    assert described["check"] == {"status": "passed", "reason": "", "max_difference": 2e-6}
    assert described["card"] is card


def test_a_fine_tuned_version_that_reads_tiles_says_how_the_windows_slide():
    card = unet_card(tile_size=256)
    check = {"size": 256, "tiles": {"step": 192, "max_side": 4096}, "check": "skipped", "check_reason": "why"}
    described = ed.finetuned_region_description(card, {}, RESNET, check)
    assert described["input"]["shape"] == ["batch", 3, 256, 256] and described["outputs"][0]["shape"][1:] == [
        4,
        256,
        256,
    ]
    assert described["preprocessing"]["resize"] == ed.KEEP_SCALE
    tiles = described["tiles"]
    assert (tiles["size"], tiles["step"], tiles["max_side"]) == (256, 192, 4096)
    assert "averaged where they overlap" in tiles["merge"] and "padded" in tiles["windows"]
    assert described["postprocessing"]["region_threshold"] == 0.5
    assert described["check"] == {"status": "skipped", "reason": "why", "max_difference": None}


def test_a_fine_tuned_description_without_the_size_of_the_worker_falls_back_on_the_card():
    described = ed.finetuned_region_description(unet_card(), {}, RESNET, {})
    assert described["input"]["shape"] == ["batch", 3, 384, 384] and described["outputs"][0]["shape"][1] == 4


def test_both_descriptions_of_regions_say_the_same_about_how_the_planes_are_read():
    dense = ed.region_description(region_card(), {}, DINO, {"check": "skipped"})["postprocessing"]
    unet = ed.finetuned_region_description(unet_card(), {}, RESNET, {"check": "skipped"})["postprocessing"]
    for key in ("resize", "class", "region_threshold", "class_thresholds"):
        assert dense[key] == unet[key]
