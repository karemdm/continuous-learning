"""The RF-DETR network of ``det-finetune-rfdetr``, through ``transformers`` (``RfDetrForObjectDetection``).

Everything heavy is imported when the network is built (``torch``, ``transformers``, ``safetensors``), so the
worker module loads in a Python without them and its tests run on the NumPy engine of ``det_finetune.py``.

The network is built from the architecture the component gives (``component.detector.config``: the
``RfDetrConfig`` of the variant, without its class names) with one output per class of the job. The pretrained
weights are the ``model.safetensors`` the server downloaded with the person's consent (pinned revision and
SHA-256); the class heads, whose shape depends on the number of classes, start from rows of the pretrained
ones (``_rfdetr_heads.py``): for each class, the pretrained class that scores its boxes highest on a few
training images, else the first rows, as the authors do. The worker never downloads anything.
``spec["test"]["random_weights"]`` builds the network without weights (the self-check and the contract tests
with the real network). A **warm start** begins from the weights of an earlier version of the same variant and
classes (``start``) instead of the pretrained ones.

**Training** follows the recipe of the RF-DETR authors: AdamW with weight decay 1e-4, the backbone at 1.5
times the learning rate of the rest with a layer-wise decay (each block of the ViT at 0.8 times the rate of
the next one, the patch and position embeddings the lowest, ``layer_factor``), or frozen with
``freeze_backbone``; without the decay the first steps move the embeddings so much that the pretrained
features are lost. Gradients are clipped to a norm of 0.1, batches accumulated to about 16 images (fewer on a
small set, ``plan``), a cosine schedule over the
epochs. The loss is the one the model computes from the labels (focal classification, L1 and
generalised IoU on boxes, Hungarian matching): boxes go in as relative ``(cx, cy, w, h)``, which a
squash resize leaves unchanged.

**Prediction**: the sigmoid of the class logits gives, for each of the 300 queries, its best class and its
score; the ``MAX_BOXES`` best queries become boxes (relative ``x, y, w, h``). The core applies the threshold
and the suppression.

**Export**: ``model.onnx`` takes the normalised image and gives ``scores`` (the sigmoid of the logits, one per
query and class) and ``boxes`` (relative ``cx, cy, w, h`` per query), the outputs before the threshold.

**The check of the export** compares the file with the network query by query. The network takes its
``num_queries`` best encoder proposals with a top-k, and each query of the decoder starts from the proposal of
its rank; two proposals whose scores differ by less than the rounding between PyTorch and ONNX Runtime (a few
millionths) can be taken in the other order, and the two queries then answer for each other's place, so the
boxes differ by tenths although both programs are right. When the plain comparison fails, ``file_order``
reads the proposals the file took (the indices of its ``TopK``) and runs the network taking the same ones:
the check passes only if those are a top-k of the network's own scores (each within ``ONNX_TOLERANCE`` of the
score the network has at that rank) and every output then agrees within ``ONNX_TOLERANCE``.
"""

import functools
import importlib
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from _common import ONNX_OPSET, ONNX_TOLERANCE
from _rfdetr_heads import head_rows, keep_class_rows, pick_rows

BACKBONE_PREFIX = "model.backbone"
BACKBONE_LR_FACTOR = 1.5
LAYER_DECAY = 0.8  # the learning rate of a ViT block of the backbone over that of the next one
BLOCK = re.compile(r"\.encoder\.layer\.(\d+)\.")
WEIGHT_DECAY = 1e-4
CLIP_NORM = 0.1
MAX_BOXES = 100  # the best queries kept per image
WEIGHTS_NAME = "model.safetensors"
SELECTION_OP = "TopK"  # the ONNX operator of the choice of the encoder proposals


def block_of(config: dict[str, Any]) -> int:
    """Give the side every input resolution must be a multiple of: the patch size times the windows.

    Args:
        config: the architecture (its ``backbone_config``).

    Returns:
        ``patch_size * num_windows`` (32 for most variants, 56 for Base).
    """
    backbone: dict[str, Any] = config.get("backbone_config") or {}
    return int(backbone.get("patch_size", 16)) * int(backbone.get("num_windows", 2))


def smallest_resolution(config: dict[str, Any]) -> int:
    """Give the smallest input the network runs on: enough patches for every query of the first stage.

    Args:
        config: the architecture (``num_queries`` and its ``backbone_config``).

    Returns:
        A multiple of the block whose patches are at least ``num_queries`` (288 for most variants).
    """
    backbone: dict[str, Any] = config.get("backbone_config") or {}
    side = math.ceil(math.sqrt(int(config.get("num_queries", 300)))) * int(backbone.get("patch_size", 16))
    block = block_of(config)
    return math.ceil(side / block) * block


def fit_resolution(asked: int, block: int) -> int:
    """Round an input resolution to the nearest multiple of the block, at least one block.

    Args:
        asked: the resolution asked for, in pixels.
        block: the multiple.

    Returns:
        The resolution the network runs at.
    """
    return max(block, int(round(asked / block)) * block)


class RfDetrEngine:
    """RF-DETR from ``transformers``, trained and run on one device.

    Another DETR of ``transformers`` with the same loss and outputs (``_dfine.DFineEngine``) changes only the
    class attributes and the hook of the export.

    Args:
        spec: the content of ``spec.json``.
    """

    CONFIG_CLASS = "RfDetrConfig"
    MODEL_CLASS = "RfDetrForObjectDetection"
    BACKBONE_FACTOR = BACKBONE_LR_FACTOR
    LAYER_DECAY = LAYER_DECAY
    KEEP_CLASS_ROWS = True  # the class heads of another size start from the pretrained rows
    BACKBONE_PREFIX = BACKBONE_PREFIX  # the names of the parameters of the backbone start with it
    OUTPUTS: tuple[str, ...] = ("scores", "boxes")  # the outputs of the exported file, in this order
    FIXED_STRIDE = 0  # a multiple every input side must be, or 0 for the block of the variant
    FIXED_CHECK_SIZE = 0  # the input side of the self-check, or 0 for the smallest the variant runs on

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get("detector") or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.config: dict[str, Any] = dict(component.get("config") or {})
        self.weights = component.get("weights")
        asked = params.get("resolution", "auto")
        native = int(component.get("size", 384))
        self.size = self.fit_size(native if str(asked) == "auto" else int(asked))
        self.mean = [float(value) for value in component.get("mean", [0.485, 0.456, 0.406])]
        self.std = [float(value) for value in component.get("std", [0.229, 0.224, 0.225])]
        self.interpolation = str(component.get("interpolation", "bilinear"))
        self.device = str(spec.get("device") or "cpu")
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.learning_rate = float(params.get("learning_rate", 1e-4))
        self.freeze_backbone = bool(params.get("freeze_backbone", False))
        self.epochs = max(1, int(params.get("epochs", 1)))
        self.batch_size = max(1, int(params.get("batch_size", 4)))
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.mirror = True  # the training images are mirrored at random
        self.torch: Any = None
        self.model: Any = None
        self.optimizer: Any = None
        self.schedule: Any = None
        self.accumulated = 0
        self.accumulate = 1  # batches per optimiser step (``plan``)
        self.dropped: list[str] = []
        self.examples: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]] = []
        self.rows: list[int] = []  # the pretrained class row each class started from

    def fit_size(self, asked: int) -> int:
        """Give the input side the network runs at for a resolution asked for.

        Args:
            asked: the resolution, in pixels.

        Returns:
            The nearest multiple of ``FIXED_STRIDE``, or of the block of the variant.
        """
        return fit_resolution(asked, self.FIXED_STRIDE or block_of(self.config))

    def check_size(self) -> int:
        """Give the input side of the self-check: ``FIXED_CHECK_SIZE``, or the smallest the network runs on.

        Returns:
            The side, in pixels.
        """
        return self.FIXED_CHECK_SIZE or smallest_resolution(self.config)

    def modules(self) -> tuple[Any, Any]:
        """Import ``torch`` and ``transformers``.

        Returns:
            The two modules.
        """
        self.torch = importlib.import_module("torch")
        return self.torch, importlib.import_module("transformers")

    def network_config(self, classes: list[str]) -> dict[str, Any]:
        """Give the configuration arguments of the variant with one output per class.

        Args:
            classes: the class ids of the job.

        Returns:
            The arguments.
        """
        names = {number: name for number, name in enumerate(classes)}
        return {
            **self.config,
            "id2label": names,
            "label2id": {name: number for number, name in names.items()},
        }

    def build(
        self,
        classes: list[str],
        pretrained: bool,
        start: Path | None = None,
        examples: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]] | None = None,
    ) -> None:
        """Build the network, with the pretrained weights when asked, and its optimiser.

        Args:
            classes: the class ids of the job.
            pretrained: load ``component.detector.weights`` (always false with ``random_weights``).
            start: the weights of an earlier version with the same classes (a warm start), loaded instead.
            examples: training images ``(3, size, size)`` with their relative ``(cx, cy, w, h)`` boxes and
                class numbers, to pick the pretrained class rows each class starts from.

        Raises:
            FileNotFoundError: if the pretrained weights file is missing.
        """
        torch, transformers = self.modules()
        torch.manual_seed(self.seed)
        self.examples = list(examples or [])
        config = getattr(transformers, self.CONFIG_CLASS)(**self.network_config(classes))
        if start is not None:
            model = self.load_pretrained(transformers, config, start)
        elif pretrained and not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            model = self.load_pretrained(transformers, config, Path(str(self.weights)))
        else:
            model = getattr(transformers, self.MODEL_CLASS)(config)
        if self.freeze_backbone:
            for name, parameter in model.named_parameters():
                if name.startswith(self.BACKBONE_PREFIX):
                    parameter.requires_grad_(False)
        self.model = model.to(self.device)
        self.make_optimiser()

    def load_pretrained(self, transformers: Any, config: Any, path: Path) -> Any:
        """Build the network from a weights file; the class heads of another size start from pretrained rows.

        ``from_pretrained`` renames the tensors of a checkpoint in the layout of the original authors (the
        published RF-DETR weights) to the names of ``transformers``; copying the tensors by name would keep
        almost none of them and train from random weights.

        Args:
            transformers: the ``transformers`` module.
            config: the configuration of the network.
            path: the ``model.safetensors`` file (pretrained, or of an earlier version).

        Returns:
            The network.
        """
        load_file = importlib.import_module("safetensors.torch").load_file
        checkpoint = load_file(str(path))
        model, info = getattr(transformers, self.MODEL_CLASS).from_pretrained(
            None,
            config=config,
            state_dict=checkpoint,
            ignore_mismatched_sizes=True,
            output_loading_info=True,
            dtype=self.torch.float32,
        )
        mismatched = [key[0] if isinstance(key, tuple) else key for key in info.get("mismatched_keys", [])]
        if self.KEEP_CLASS_ROWS and mismatched:
            sources = head_rows(checkpoint, mismatched)
            classes = int(config.num_labels)
            self.rows = [number % sources for number in range(classes)] if sources else []
            if sources and self.examples:
                self.rows = self.example_rows(transformers, checkpoint, sources, classes)
            keep_class_rows(self.torch, model, checkpoint, mismatched, self.rows)
        self.dropped = sorted({*info.get("unexpected_keys", []), *mismatched})
        return model

    def example_rows(
        self, transformers: Any, checkpoint: dict[str, Any], sources: int, classes: int
    ) -> list[int]:
        """Run the pretrained network with all its classes on the examples and pick a row for each class.

        Args:
            transformers: the ``transformers`` module.
            checkpoint: the tensors of the pretrained weights, by name.
            sources: the classes of the pretrained heads.
            classes: the classes of the job.

        Returns:
            The pretrained row each class starts from (``pick_rows``).
        """
        torch = self.torch
        config = getattr(transformers, self.CONFIG_CLASS)(**{**self.config, "num_labels": sources})
        full = getattr(transformers, self.MODEL_CLASS).from_pretrained(
            None, config=config, state_dict=checkpoint, dtype=torch.float32
        )
        full = full.to(self.device).eval()
        found: list[tuple[np.ndarray, np.ndarray]] = []
        with torch.inference_mode():
            for pixels, _ in self.examples:
                output = full(pixel_values=self.tensor(pixels[None]))
                scores = output.logits[0].float().sigmoid().cpu().numpy()
                found.append((scores, output.pred_boxes[0].float().cpu().numpy()))
        del full
        rows: list[int] = pick_rows(found, [target for _, target in self.examples], classes, sources)
        return rows

    def plan(self, accumulate: int, epochs: int) -> None:
        """Set the batches per optimiser step and the epochs of the cosine schedule, before ``build``.

        Args:
            accumulate: the batches per optimiser step.
            epochs: the epochs the training runs.
        """
        self.accumulate = max(1, accumulate)
        self.epochs = max(1, epochs)

    def make_optimiser(self) -> None:
        """Make AdamW (the backbone at 1.5 times the learning rate, decayed by layer) and the schedule."""
        torch = self.torch
        layers = int((self.config.get("backbone_config") or {}).get("num_hidden_layers", 12))
        factors: dict[float, list[Any]] = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            factor = 1.0
            if name.startswith(self.BACKBONE_PREFIX):
                factor = self.BACKBONE_FACTOR * layer_factor(name, layers, self.LAYER_DECAY)
            factors.setdefault(factor, []).append(parameter)
        groups = [{"params": params, "lr": self.learning_rate * factor} for factor, params in factors.items()]
        self.optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs)
        self.accumulated = 0

    def tensor(self, pixels: np.ndarray) -> Any:
        """Move a batch to the device.

        Args:
            pixels: float32 ``(N, 3, size, size)``, normalised.

        Returns:
            The tensor.
        """
        return self.torch.from_numpy(np.ascontiguousarray(pixels)).to(self.device)

    def train_step(self, pixels: np.ndarray, targets: list[tuple[np.ndarray, np.ndarray]]) -> float:
        """Learn from one batch; the optimiser steps once ``accumulate`` batches were seen.

        Args:
            pixels: float32 ``(N, 3, size, size)``.
            targets: per image, its relative ``(cx, cy, w, h)`` boxes ``(n, 4)`` and class numbers ``(n,)``.

        Returns:
            The loss of the batch.
        """
        torch = self.torch
        self.model.train()
        labels = [
            {
                "class_labels": torch.from_numpy(classes.astype(np.int64)).to(self.device),
                "boxes": torch.from_numpy(boxes.astype(np.float32)).to(self.device),
            }
            for boxes, classes in targets
        ]
        steps = self.accumulate
        loss = self.model(pixel_values=self.tensor(pixels), labels=labels).loss
        (loss / steps).backward()
        self.accumulated += 1
        if self.accumulated >= steps:
            self.step()
        return float(loss.detach().cpu())

    def step(self) -> None:
        """Clip the gradients and step the optimiser."""
        parameters = [item for item in self.model.parameters() if item.requires_grad]
        self.torch.nn.utils.clip_grad_norm_(parameters, CLIP_NORM)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.accumulated = 0

    def end_epoch(self) -> None:
        """Step what is left of the accumulation and the schedule."""
        if self.accumulated:
            self.step()
        self.schedule.step()

    def predict(self, pixels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Find the boxes of a batch.

        Args:
            pixels: float32 ``(N, 3, size, size)``.

        Returns:
            Per image: relative ``x, y, w, h`` boxes ``(n, 4)``, class numbers ``(n,)`` and scores ``(n,)``.
        """
        torch = self.torch
        self.model.eval()
        with torch.inference_mode():
            found = self.model(pixel_values=self.tensor(pixels))
            probabilities = found.logits.float().sigmoid().cpu().numpy()
            centres = found.pred_boxes.float().cpu().numpy()
        return [decode_queries(probabilities[row], centres[row]) for row in range(probabilities.shape[0])]

    def state(self) -> dict[str, Any]:
        """Copy the weights (the best epoch so far).

        Returns:
            Name to a CPU copy of each tensor.
        """
        return {name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()}

    def load_state(self, state: dict[str, Any]) -> None:
        """Put back weights copied with ``state``.

        Args:
            state: the copy.
        """
        self.model.load_state_dict(state)

    def save(self, folder: Path) -> str:
        """Write the weights.

        Args:
            folder: the ``weights`` folder.

        Returns:
            The file name.
        """
        save_file = importlib.import_module("safetensors.torch").save_file
        save_file(
            {name: value.contiguous() for name, value in self.state().items()}, str(folder / WEIGHTS_NAME)
        )
        return WEIGHTS_NAME

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Build the network of a version and load its weights.

        Args:
            folder: the ``weights`` folder.
            classes: the classes of the version.
            file: the weights file name.
        """
        self.random_weights = True
        self.build(classes, pretrained=False)
        load_file = importlib.import_module("safetensors.torch").load_file
        self.model.load_state_dict(load_file(str(folder / file)))

    def export(self, target: Path, example: np.ndarray) -> tuple[np.ndarray, ...]:
        """Write ``model.onnx`` (input ``image``, the outputs of ``OUTPUTS``) from the loaded version.

        Args:
            target: the ``model.onnx`` path.
            example: a normalised batch ``(N, 3, size, size)``, float32.

        Returns:
            The outputs of the network on the example, in the order of ``OUTPUTS`` (``scores`` and ``boxes``),
            to compare with the exported file.
        """
        torch, _ = self.modules()
        module = self.export_module(torch)
        self.prepare_export(torch)
        tensor = torch.from_numpy(example).to(self.device)
        torch.onnx.export(
            module,
            (tensor,),
            str(target),
            input_names=["image"],
            output_names=list(self.OUTPUTS),
            dynamic_axes={name: {0: "batch"} for name in ("image", *self.OUTPUTS)},
            opset_version=ONNX_OPSET,
            dynamo=False,
        )
        with torch.inference_mode():
            outputs = module(tensor)
        return tuple(item.float().cpu().numpy() for item in outputs)

    def export_function(self) -> Any:
        """Give the ``forward`` of the exported module.

        Returns:
            A function ``(module, image) -> (scores, boxes)``.
        """
        return export_forward

    def export_module(self, torch: Any) -> Any:
        """Wrap the network in the module the export traces, in eval mode.

        Args:
            torch: the ``torch`` module.

        Returns:
            The module (``inner`` is the network, ``forward`` is ``export_function``).
        """
        module = type("DetrExport", (torch.nn.Module,), {"forward": self.export_function()})()
        module.inner = self.model
        module.eval()  # the export puts back the mode of the wrapper, and of the network under it
        return module

    def queries(self) -> int:
        """Give the number of queries of the decoder: the encoder proposals the network takes.

        Returns:
            ``num_queries`` of the loaded network.
        """
        return int(self.model.config.num_queries)

    def selected_outputs(
        self, example: np.ndarray, selections: list[np.ndarray]
    ) -> tuple[tuple[np.ndarray, ...], float, int] | None:
        """Run the exported module taking the given encoder proposals instead of its own best ones.

        Every ``torch.topk`` of ``queries`` items (the choice of the proposals) takes, in turn, the indices of
        ``selections`` and the scores the network has for them.

        Args:
            example: the normalised batch of the export.
            selections: per choice of the network, the indices ``(N, queries)`` to take, in their order.

        Returns:
            The outputs, in the order of ``OUTPUTS``, the largest difference between the score of a proposal
            taken and the score the network has at the same rank, and the number of ranks where the proposal
            taken is not the network's own; None when the network makes another number of choices.
        """
        torch, _ = self.modules()
        module = self.export_module(torch)
        queries = self.queries()
        original = torch.topk
        taken = TakenTopk(torch, original, queries, selections)
        tensor = torch.from_numpy(example).to(self.device)
        torch.topk = taken
        try:
            with torch.inference_mode():
                outputs = module(tensor)
        finally:
            torch.topk = original
        if len(taken.gaps) != len(selections):
            return None
        arrays = tuple(item.float().cpu().numpy() for item in outputs)
        return arrays, max(taken.gaps, default=0.0), sum(taken.moved)

    def prepare_export(self, torch: Any) -> None:
        """Make the network traceable at the input size (the position table of the backbone).

        Args:
            torch: the ``torch`` module.
        """
        fix_positions(torch, self.model, self.size)

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries, for the card.

        Returns:
            ``{torch, transformers}``.
        """
        torch, transformers = self.modules()
        return {"torch": str(torch.__version__), "transformers": str(transformers.__version__)}


class TakenTopk:
    """Stand in for ``torch.topk``, taking given proposals at each choice of ``queries`` items.

    Attributes:
        gaps: per choice, the largest difference between the network's own score and the score taken.
        moved: per choice, the number of ranks where the proposal taken is not the network's own.
    """

    def __init__(self, torch: Any, original: Any, queries: int, selections: list[np.ndarray]) -> None:
        """Keep what each call needs.

        Args:
            torch: the ``torch`` module.
            original: the real ``torch.topk``.
            queries: the number of items of the choice of the proposals.
            selections: per choice, the indices ``(N, queries)`` to take, in their order.
        """
        self.torch = torch
        self.original = original
        self.queries = queries
        self.selections = selections
        self.gaps: list[float] = []
        self.moved: list[int] = []

    def __call__(self, values: Any, k: int, *args: Any, **kwargs: Any) -> Any:
        """Give the network's own top ``k``, or the given proposals when this is a choice of the proposals.

        Args:
            values: the scores.
            k: the number of items.
            *args: the other positional arguments of ``torch.topk``.
            **kwargs: the other keyword arguments of ``torch.topk``.

        Returns:
            The ``topk`` result.
        """
        own = self.original(values, k, *args, **kwargs)
        if k != self.queries or len(self.gaps) >= len(self.selections):
            return own
        dim = int(kwargs.get("dim", args[0] if args else -1))
        indices = self.torch.from_numpy(self.selections[len(self.gaps)].astype(np.int64)).to(values.device)
        scores = values.gather(dim, indices)
        self.gaps.append(float((own.values - scores).nan_to_num(nan=0.0).abs().max()))  # nan: both -inf
        self.moved.append(int((own.indices != indices).sum()))
        return self.torch.return_types.topk((scores, indices))


def layer_factor(name: str, layers: int, decay: float) -> float:
    """Give the share of the backbone learning rate of a parameter of the backbone, by its depth.

    The patch and position embeddings are at depth 0, block ``i`` of the ViT at ``i + 1``, the rest of the
    backbone (the projector) at ``layers + 1``; the share is ``decay ** (layers + 1 - depth)``.

    Args:
        name: the name of the parameter.
        layers: the blocks of the ViT.
        decay: the decay from one depth to the next (1: none).

    Returns:
        The share, 1 for the parameters after the last block.
    """
    depth = layers + 1
    block = BLOCK.search(name)
    if ".embeddings." in name:
        depth = 0
    elif block is not None:
        depth = int(block.group(1)) + 1
    return float(decay ** (layers + 1 - depth))


def fix_positions(torch: Any, model: Any, size: int) -> None:
    """Freeze the position embeddings of the backbone at the input size, for the ONNX export.

    While tracing, the backbone always resizes its position table with an antialiased bicubic interpolation
    that ONNX has no operator for; the file has one input size, so the table is resized once here and kept.

    Args:
        torch: the ``torch`` module.
        model: the network.
        size: the input side of the export.
    """
    with torch.no_grad():
        for part in model.modules():
            if not (hasattr(part, "interpolate_pos_encoding") and hasattr(part, "position_embeddings")):
                continue
            patches = (size // int(part.patch_size)) ** 2
            shape = (1, patches + 1, int(part.position_embeddings.shape[-1]))
            table = part.interpolate_pos_encoding(part.position_embeddings.new_zeros(shape), size, size)
            part.interpolate_pos_encoding = functools.partial(fixed_positions, table.detach())


def fixed_positions(table: Any, embeddings: Any, height: int, width: int) -> Any:
    """Give the position table resized beforehand (``fix_positions``), whatever the call asks.

    Args:
        table: the resized table.
        embeddings: ignored.
        height: ignored.
        width: ignored.

    Returns:
        The table.
    """
    return table


def file_selections(target: Path, example: np.ndarray, queries: int) -> list[np.ndarray]:
    """Give the encoder proposals an exported file takes: the indices of its ``TopK`` of ``queries`` items.

    The file is run once more in ONNX Runtime with the indices of every ``TopK`` as extra outputs (on a copy
    in memory; the file is not changed).

    Args:
        target: the ``model.onnx`` file.
        example: the input it was checked on.
        queries: the number of queries of the network.

    Returns:
        Per choice of proposals, in the order of the graph, the indices ``(N, queries)``.
    """
    onnx = importlib.import_module("onnx")
    onnxruntime = importlib.import_module("onnxruntime")
    model = onnx.load(str(target))
    names = [node.output[1] for node in model.graph.node if node.op_type == SELECTION_OP]
    if not names:
        return []
    model.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in names)
    runtime = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    found = [np.asarray(item) for item in runtime.run(names, {"image": example})]
    return [item for item in found if item.ndim == 2 and item.shape[1] == queries]


def file_order(engine: Any, target: Path, example: np.ndarray) -> tuple[tuple[np.ndarray, ...], int] | None:
    """Give the outputs of the network when it takes the encoder proposals the exported file took.

    Args:
        engine: the engine of the exported version (``selected_outputs``).
        target: the ``model.onnx`` file.
        example: the input it was checked on.

    Returns:
        The outputs, in the order of the outputs of the file, and the number of ranks where the file took
        another proposal than the network; None when the file takes no proposals the network could take: none
        are found, or one of them scores more than ``ONNX_TOLERANCE`` below the one at its rank.
    """
    selections = file_selections(target, example, engine.queries())
    if not selections:
        return None
    again = engine.selected_outputs(example, selections)
    if again is None or not again[1] <= ONNX_TOLERANCE:
        return None
    return again[0], again[2]


def reorder_reason(moved: int) -> str:
    """Give the ``check_reason`` of a file compared taking the proposals it took (``file_order``).

    Args:
        moved: the ranks where the file took another proposal than the network.

    Returns:
        The reason.
    """
    return f"{moved} near-equal proposals taken in another order; compared taking the same ones"


def export_forward(self: Any, image: Any) -> tuple[Any, Any]:
    """The ``forward`` of the exported module: the class scores and the boxes of every query.

    Args:
        self: the module (``inner`` is the network).
        image: the normalised batch.

    Returns:
        ``(scores, boxes)``: the sigmoid of the logits ``(N, queries, classes)`` and the relative
        ``(cx, cy, w, h)`` boxes ``(N, queries, 4)``.
    """
    output = self.inner(pixel_values=image)
    return output.logits.sigmoid(), output.pred_boxes


def decode_queries(
    probabilities: np.ndarray, centres: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn the queries of one image into its best boxes.

    Args:
        probabilities: ``(queries, classes)`` sigmoid scores.
        centres: ``(queries, 4)`` relative ``(cx, cy, w, h)``.

    Returns:
        Relative ``x, y, w, h`` boxes, class numbers and scores of the ``MAX_BOXES`` best queries, best first,
        clipped to the image.
    """
    labels = probabilities.argmax(axis=1)
    scores = probabilities[np.arange(probabilities.shape[0]), labels]
    order = np.argsort(-scores, kind="stable")[:MAX_BOXES]
    cx, cy, w, h = (centres[order, column] for column in range(4))
    x0 = np.clip(cx - w / 2, 0.0, 1.0)
    y0 = np.clip(cy - h / 2, 0.0, 1.0)
    x1 = np.clip(cx + w / 2, 0.0, 1.0)
    y1 = np.clip(cy + h / 2, 0.0, 1.0)
    boxes = np.stack([x0, y0, x1 - x0, y1 - y0], axis=1).astype(np.float32)
    return boxes, labels[order].astype(np.int64), scores[order].astype(np.float32)
