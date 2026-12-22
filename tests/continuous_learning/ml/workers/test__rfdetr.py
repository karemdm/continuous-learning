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


class Chooser:
    """An engine that runs its network on the proposals it is given, with a gap fixed by the test."""

    def __init__(self, gap: float, runs: bool = True) -> None:
        self.gap, self.runs, self.taken = gap, runs, None

    def queries(self) -> int:
        return 3

    def selected_outputs(self, example, selections):
        self.taken = selections
        return ((np.ones((1, 3, 2), np.float32),), self.gap, 2) if self.runs else None


def test_the_file_order_is_compared_only_when_its_proposals_are_a_top_k_of_the_network(monkeypatch, tmp_path):
    taken = [np.array([[0, 2, 1]])]
    monkeypatch.setattr(_rfdetr, "file_selections", lambda target, example, queries: taken)
    example = np.zeros((1, 3, 8, 8), np.float32)
    near = Chooser(1e-6)
    outputs, moved = _rfdetr.file_order(near, tmp_path / "model.onnx", example)
    assert near.taken is taken and moved == 2 and outputs[0].shape == (1, 3, 2)
    assert _rfdetr.file_order(Chooser(0.5), tmp_path / "model.onnx", example) is None  # a worse proposal
    assert _rfdetr.file_order(Chooser(float("nan")), tmp_path / "model.onnx", example) is None
    assert _rfdetr.file_order(Chooser(0.0, runs=False), tmp_path / "model.onnx", example) is None
    monkeypatch.setattr(_rfdetr, "file_selections", lambda target, example, queries: [])
    assert _rfdetr.file_order(Chooser(0.0), tmp_path / "model.onnx", example) is None


@pytest.mark.ml
def test_each_query_starts_from_the_proposal_of_its_rank_so_equal_proposals_in_another_order_move_boxes():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    component = Components().get("rfdetr")
    config = component.variant_config(component.variant("nano"))
    config.pop("resolution")
    size = _rfdetr.smallest_resolution(config)
    spec = {"component": {"detector": {"config": config, "size": size}}, "test": {"random_weights": True}}
    engine = _rfdetr.RfDetrEngine(spec)
    engine.build(["a", "b"], pretrained=False)
    example = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    queries = engine.queries()
    in_order = np.arange(queries)[None]
    assert engine.selected_outputs(example, [in_order])[1] > _rfdetr.ONNX_TOLERANCE  # not its best proposals
    head = engine.model.model.enc_out_class_embed[0]
    with torch.no_grad():  # every proposal scores the same: any order is a top-k of the network
        head.weight.zero_()
        head.bias.zero_()
    (_, boxes), gap, _ = engine.selected_outputs(example, [in_order])
    swapped = in_order.copy()
    swapped[0, [0, 1]] = swapped[0, [1, 0]]
    (_, boxes_again), gap_again, _ = engine.selected_outputs(example, [swapped])
    assert gap == gap_again == 0.0
    assert np.abs(boxes_again[0, :2] - boxes[0, :2]).max() > _rfdetr.ONNX_TOLERANCE
    assert engine.selected_outputs(example, [in_order, in_order]) is None  # the network chooses once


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
