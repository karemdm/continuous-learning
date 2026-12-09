"""The RF-DETR engine: the input resolution, the queries turned into boxes, the config, the weights."""

import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _rfdetr
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def test_the_block_is_the_patch_size_times_the_windows():
    assert _rfdetr.block_of({"backbone_config": {"patch_size": 14, "num_windows": 4}}) == 56
    assert _rfdetr.block_of({}) == 32
    assert _rfdetr.smallest_resolution({"num_queries": 300}) == 288  # 18 x 18 patches of 16, a multiple of 32
    base = {"num_queries": 300, "backbone_config": {"patch_size": 14, "num_windows": 4}}
    assert _rfdetr.smallest_resolution(base) == 280


def test_a_resolution_is_rounded_to_the_block_and_never_below_it():
    assert _rfdetr.fit_resolution(560, 56) == 560
    assert _rfdetr.fit_resolution(640, 56) == 616
    assert _rfdetr.fit_resolution(10, 32) == 32


def test_the_engine_reads_the_component_and_the_parameters():
    spec = {
        "component": {
            "detector": {"config": {"backbone_config": {"patch_size": 14, "num_windows": 4}}, "size": 560}
        },
        "params": {"resolution": "640", "learning_rate": 0.0002, "freeze_backbone": True},
    }
    engine = _rfdetr.RfDetrEngine(spec)
    assert engine.size == 616 and engine.learning_rate == 0.0002 and engine.freeze_backbone is True
    assert _rfdetr.RfDetrEngine({**spec, "params": {}}).size == 560


def test_the_config_names_one_output_per_class():
    engine = _rfdetr.RfDetrEngine({"component": {"detector": {"config": {"d_model": 256}}}})
    config = engine.network_config(["c001", "c002"])
    assert config["id2label"] == {0: "c001", 1: "c002"} and config["label2id"] == {"c001": 0, "c002": 1}
    assert config["d_model"] == 256


def test_the_best_queries_become_clipped_corner_boxes():
    probabilities = np.array([[0.1, 0.9], [0.7, 0.2], [0.05, 0.01]], np.float32)
    centres = np.array([[0.5, 0.5, 0.2, 0.4], [0.05, 0.5, 0.2, 0.2], [0.5, 0.5, 0.1, 0.1]], np.float32)
    boxes, labels, scores = _rfdetr.decode_queries(probabilities, centres)
    assert labels.tolist() == [1, 0, 0] and scores.tolist() == pytest.approx([0.9, 0.7, 0.05])
    assert boxes[0].tolist() == pytest.approx([0.4, 0.3, 0.2, 0.4])
    assert boxes[1].tolist() == pytest.approx([0.0, 0.4, 0.15, 0.2])


def test_without_its_weights_file_the_network_is_not_built(tmp_path):
    pytest.importorskip("transformers")
    engine = _rfdetr.RfDetrEngine({"component": {"detector": {"weights": str(tmp_path / "missing")}}})
    with pytest.raises(FileNotFoundError):
        engine.build(["c001"], pretrained=True)


def test_the_plan_sets_the_batches_per_step_and_the_epochs_of_the_schedule():
    engine = _rfdetr.RfDetrEngine({"params": {"epochs": 20, "batch_size": 2}})
    assert (engine.accumulate, engine.epochs) == (1, 20)
    engine.plan(3, 43)
    assert (engine.accumulate, engine.epochs) == (3, 43)
    engine.plan(0, 0)
    assert (engine.accumulate, engine.epochs) == (1, 1)


def test_a_parameter_finds_its_tensor_in_the_layout_of_the_authors():
    checkpoint = {
        "class_embed.weight": 1,
        "transformer.enc_out_class_embed.0.weight": 2,
        "a.x.w": 3,
        "b.x.w": 4,
    }
    assert _rfdetr.checkpoint_name("class_embed.weight", checkpoint) == "class_embed.weight"
    found = _rfdetr.checkpoint_name("model.enc_out_class_embed.0.weight", checkpoint)
    assert found == "transformer.enc_out_class_embed.0.weight"
    assert _rfdetr.checkpoint_name("c.x.w", checkpoint) is None  # two candidates: none is taken
    assert _rfdetr.checkpoint_name("model.missing", checkpoint) is None


def test_a_class_head_of_another_size_starts_from_the_chosen_pretrained_rows():
    torch = pytest.importorskip("torch")
    model = torch.nn.ModuleDict({"head": torch.nn.Linear(4, 3), "other": torch.nn.Linear(4, 2)})
    rows = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    checkpoint = {"head.weight": rows, "head.bias": torch.tensor([7.0, 8.0, 9.0]), "other.weight": rows}
    other = model["other"].weight.detach().clone()
    _rfdetr.keep_class_rows(torch, model, checkpoint, ["head.weight", "head.bias", "other.weight"], [2, 0, 2])
    assert torch.equal(model["head"].weight, rows[[2, 0, 2]])
    assert model["head"].bias.tolist() == [9.0, 7.0, 9.0]
    assert torch.equal(model["other"].weight, other)  # two rows for three classes: left as it is
    model = torch.nn.ModuleDict({"head": torch.nn.Linear(3, 3)})
    before = model["head"].weight.detach().clone()
    _rfdetr.keep_class_rows(torch, model, checkpoint, ["head.weight"], [0, 1, 2])  # another width
    assert torch.equal(model["head"].weight, before)


def test_the_backbone_learns_slower_the_closer_a_parameter_is_to_the_image():
    embeddings = _rfdetr.layer_factor("model.backbone.backbone.embeddings.patch_embeddings.weight", 12, 0.8)
    first = _rfdetr.layer_factor("model.backbone.backbone.encoder.layer.0.mlp.fc1.weight", 12, 0.8)
    last = _rfdetr.layer_factor("model.backbone.backbone.encoder.layer.11.mlp.fc1.weight", 12, 0.8)
    projector = _rfdetr.layer_factor("model.backbone.projector.projector_layer.conv1.conv.weight", 12, 0.8)
    assert embeddings == pytest.approx(0.8**13) and first == pytest.approx(0.8**12)
    assert last == pytest.approx(0.8) and projector == 1.0
    assert _rfdetr.layer_factor("model.backbone.backbone.embeddings.cls_token", 12, 1.0) == 1.0


@pytest.mark.ml
def test_the_optimiser_gives_the_embeddings_the_lowest_rate_and_the_heads_the_base_rate():
    pytest.importorskip("transformers")
    component = Components().get("rfdetr")
    config = component.variant_config(component.variant("nano"))
    config.pop("resolution")
    spec = {"component": {"detector": {"config": config}}, "test": {"random_weights": True}}
    engine = _rfdetr.RfDetrEngine(spec)
    engine.build(["c001"], pretrained=False)
    rates = {id(item): group["lr"] for group in engine.optimizer.param_groups for item in group["params"]}
    named = dict(engine.model.named_parameters())
    patch = named["model.backbone.backbone.embeddings.patch_embeddings.projection.weight"]
    assert rates[id(patch)] == pytest.approx(1e-4 * 1.5 * 0.8**13)
    assert rates[id(named["class_embed.weight"])] == pytest.approx(1e-4)


def test_the_pretrained_head_size_is_read_from_the_checkpoint():
    checkpoint = {
        "class_embed.weight": np.zeros((91, 4)),
        "transformer.enc_out_class_embed.0.bias": np.zeros(91),
    }
    assert _rfdetr.head_rows(checkpoint, ["model.enc_out_class_embed.0.bias"]) == 91
    assert _rfdetr.head_rows(checkpoint, ["model.missing"]) == 0


def test_the_iou_of_centre_boxes():
    boxes = np.array([[0.5, 0.5, 0.2, 0.2], [0.9, 0.9, 0.1, 0.1]], np.float32)
    truth = np.array([[0.5, 0.5, 0.2, 0.2], [0.55, 0.5, 0.2, 0.2]], np.float32)
    overlap = _rfdetr.centre_iou(boxes, truth)
    assert overlap.shape == (2, 2)
    assert overlap[0].tolist() == pytest.approx([1.0, 0.03 / 0.05])
    assert overlap[1].tolist() == pytest.approx([0.0, 0.0])


def test_each_class_starts_from_the_pretrained_class_that_scores_its_boxes_highest():
    boxes = np.array([[0.2, 0.2, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2], [0.5, 0.5, 0.9, 0.9]], np.float32)
    scores = np.array([[0.1, 0.9, 0.0, 0.2], [0.0, 0.1, 0.1, 0.8], [0.9, 0.9, 0.9, 0.9]], np.float32)
    truth = np.array([[0.21, 0.2, 0.2, 0.2], [0.7, 0.69, 0.2, 0.2]], np.float32)
    rows = _rfdetr.pick_rows([(scores, boxes)], [(truth, np.array([0, 1]))], classes=3, sources=4)
    assert rows == [1, 3, 2]  # class 2 has no box: the first rows, as the authors do
    far = np.array([[0.9, 0.1, 0.05, 0.05]], np.float32)  # no query covers it: no vote
    assert _rfdetr.pick_rows([(scores, boxes)], [(far, np.array([0]))], classes=1, sources=4) == [0]
    empty = (np.zeros((0, 4), np.float32), np.zeros(0, np.int64))
    assert _rfdetr.pick_rows([(scores, boxes)], [empty], classes=5, sources=4) == [0, 1, 2, 3, 0]


@pytest.mark.ml
def test_a_checkpoint_in_the_layout_of_the_authors_loads_with_new_class_heads(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    save_file = pytest.importorskip("safetensors.torch").save_file
    revert_weight_conversion = pytest.importorskip("transformers.core_model_loading").revert_weight_conversion
    component = Components().get("rfdetr")
    config = component.variant_config(component.variant("nano"))
    size = config.pop("resolution")
    torch.manual_seed(1)
    source = transformers.RfDetrForObjectDetection(transformers.RfDetrConfig(**config, num_labels=3))
    stored = revert_weight_conversion(source, source.state_dict())
    assert any(name.startswith("backbone.0.") for name in stored)  # the published layout, not the model's
    save_file(
        {name: value.contiguous() for name, value in stored.items()}, str(tmp_path / "model.safetensors")
    )
    detector = {"config": config, "size": size, "weights": str(tmp_path / "model.safetensors")}
    engine = _rfdetr.RfDetrEngine({"component": {"detector": detector}})
    engine.build(["c001"], pretrained=True)
    loaded = engine.model.state_dict()
    expected = source.state_dict()
    same = [name for name in loaded if torch.equal(loaded[name], expected[name])]
    assert len(same) > 0.9 * len(loaded)
    assert "class_embed.weight" not in same and "class_embed.weight" in engine.dropped
    # the class heads of the job start from the first pretrained rows, not anew (an untrained head scores
    # every query about 0.01 and the network learnt nothing on a small set)
    assert torch.equal(loaded["class_embed.weight"], expected["class_embed.weight"][:1])
    assert torch.equal(loaded["class_embed.bias"], expected["class_embed.bias"][:1])
    for group in range(config["group_detr"]):
        name = f"model.enc_out_class_embed.{group}.weight"
        assert torch.equal(loaded[name], expected[name][:1])
    # with training images, each class starts from the pretrained row that scores its boxes highest
    pixels = np.random.default_rng(0).normal(size=(3, size, size)).astype(np.float32)
    whole = np.array([[0.5, 0.5, 1.0, 1.0]], np.float32)  # any query of the image covers part of it
    engine.build(["c001", "c002"], pretrained=True, examples=[(pixels, (whole, np.array([1])))])
    assert len(engine.rows) == 2 and engine.rows[0] == 0 and 0 <= engine.rows[1] < 3
    loaded = engine.model.state_dict()
    assert torch.equal(loaded["class_embed.weight"], expected["class_embed.weight"][engine.rows])
