"""The worker of the fine-tuning families (``cls-finetune-timm``, ``cls-finetune-dinov2``).

It fine-tunes a timm backbone for image classification.

``run.py`` loads this module by path and builds ``Family(spec)``. Operations:

- ``fit``: build the network with its pretrained weights (the file the server downloaded and checked) and a
  new linear head with one output per class, train the last ``unfrozen_blocks`` blocks (or, with ``method``
  ``lora``, low-rank updates of the attention layers of every block, see ``LoraLinear``) and the head on
  ``inputs.train``, measure the macro-F1 on ``inputs.validation`` after every epoch (an ``epoch`` line),
  keep the weights of the best epoch, stop early after ``patience`` epochs without improvement, then write
  ``weights/model.pt`` (the state dict), the softmax scores of the validation images (to calibrate the
  levels) and of ``inputs.predict`` (the images to suggest for and the reference images to measure on).
- ``predict``: load ``inputs.weights`` and write the scores of ``inputs.predict``.
- ``export``: load ``inputs.weights`` and write ``model.onnx`` (input ``image`` float32 ``(N, 3, size,
  size)`` normalised like the training, output ``logits``); when ``onnxruntime`` is installed the file is run
  once and compared with PyTorch, otherwise the check is skipped and the result says why.
- ``self_check``: a tiny training step with random weights.

Images are decoded as for the embeddings (``_embedding.decode``: 8-bit RGB after the EXIF orientation) and
squashed to ``size x size``; the training views add, by ``augmentation``, a random crop (``light``: 85 to
100% of the side, ``strong``: 60 to 100%), a horizontal mirror and a brightness/contrast jitter, and, when the
project says its images have no orientation (``params.rotations``), a random rotation by 90 degrees and a
vertical mirror. Sampling is balanced by class when ``balanced_sampling`` is on (each class drawn equally
often). Everything random comes from ``seed``: the same spec gives the same weights on the same machine.
A cancel is checked before every batch.

**LoRA** (``method: lora``, a vision transformer only): every pretrained weight stays frozen; the ``qkv`` and
``proj`` layers of the attention of every block get a trained update of rank ``lora_rank`` (``LoraLinear``),
and the head and the final norm are trained too. After the training the updates are folded into the layers,
so ``weights/model.pt`` is a plain timm state dict that ``predict`` and ``export`` read as for the other
method. No dependency beyond torch: the update is two small linear layers.
"""

import copy
import importlib
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import _checkpoint
import _embedding
import _memory
import numpy as np
import timm
import torch
from _common import ONNX_OPSET, ONNX_TOLERANCE
from PIL import Image

WEIGHTS_FILE = "weights/model.pt"
HEAD_LR_FACTOR = 10.0  # the new head learns faster than the pretrained blocks
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
CROP_SCALE = {"none": 1.0, "light": 0.85, "strong": 0.6}
JITTER = {"none": 0.0, "light": 0.1, "strong": 0.2}
NORM_NAMES = ("norm", "fc_norm", "head_drop", "conv_head", "bn2", "global_pool")
EIGHT_BITS = 255.0
SELF_CHECK_SIZE = 32
LORA = "lora"
LORA_ALPHA = (
    16.0  # the update is scaled by alpha / rank, so a larger rank does not need another learning rate
)
LORA_LAYERS = ("qkv", "proj")  # the linear layers of the attention of a timm ViT block
FINAL_NORMS = ("norm", "fc_norm")


def macro_f1(truth: np.ndarray, answer: np.ndarray, classes: int) -> tuple[float, float]:
    """Compute the macro-F1 and the accuracy of answers.

    Args:
        truth: the class index of each image.
        answer: the answered class index.
        classes: the number of classes.

    Returns:
        The macro-F1 over the classes present in the truth or the answers, and the accuracy (0 and 0 for no
        image).
    """
    if not len(truth):
        return 0.0, 0.0
    scores = []
    for index in range(classes):
        true_positive = float(np.sum((truth == index) & (answer == index)))
        denominator = float(np.sum(truth == index) + np.sum(answer == index))
        if denominator:
            scores.append(2.0 * true_positive / denominator)
    return float(np.mean(scores)) if scores else 0.0, float(np.mean(truth == answer))


def load_pixels(
    items: list[dict[str, Any]], size: int, session: Any
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Decode and squash images once, keeping them as 8-bit pixels.

    Args:
        items: ``[{id, path, ...}]``.
        size: the side of the square.
        session: the protocol session (``bad_image`` warnings).

    Returns:
        The items that could be read and their pixels, uint8 ``(n, size, size, 3)``.
    """
    kept: list[dict[str, Any]] = []
    arrays: list[np.ndarray] = []
    for item in items:
        try:
            image = _embedding.decode(str(item["path"])).resize((size, size), Image.Resampling.BICUBIC)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            session.warning("bad_image", f"cannot read {item['id']}: {error}", {"image": item["id"]})
            continue
        kept.append(item)
        arrays.append(np.asarray(image, dtype=np.uint8))
    pixels = np.stack(arrays) if arrays else np.zeros((0, size, size, 3), dtype=np.uint8)
    return kept, pixels


def augment(pixels: np.ndarray, rng: np.random.Generator, level: str, rotations: bool) -> np.ndarray:
    """Make one random training view of an image.

    Args:
        pixels: uint8 ``(size, size, 3)``.
        rng: the random generator.
        level: ``none``, ``light`` or ``strong``.
        rotations: also rotate by 90 degrees and mirror vertically (images without orientation).

    Returns:
        float32 ``(size, size, 3)`` on a 0 to 1 scale.
    """
    size = pixels.shape[0]
    view = pixels
    scale = CROP_SCALE[level]
    if scale < 1.0:
        side = int(round(size * float(np.sqrt(rng.uniform(scale, 1.0)))))
        top, left = (int(rng.integers(0, size - side + 1)) for _ in range(2))
        crop = Image.fromarray(view[top : top + side, left : left + side])
        view = np.asarray(crop.resize((size, size), Image.Resampling.BICUBIC))
    if level != "none" and rng.random() < 0.5:
        view = view[:, ::-1]
    if rotations:
        view = np.rot90(view, int(rng.integers(0, 4)))
        if rng.random() < 0.5:
            view = view[::-1]
    values = view.astype(np.float32) / np.float32(EIGHT_BITS)
    jitter = JITTER[level]
    if jitter:
        contrast = np.float32(rng.uniform(1.0 - jitter, 1.0 + jitter))
        brightness = np.float32(rng.uniform(-jitter, jitter))
        values = np.clip((values - values.mean()) * contrast + values.mean() + brightness, 0.0, 1.0)
    return np.ascontiguousarray(values)


class LoraLinear(torch.nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """A frozen linear layer plus a trained low-rank update (LoRA): ``base(x) + scale * up(down(x))``.

    ``up`` starts at zero, so the network starts exactly as the pretrained one. ``merged`` folds the update
    into a plain ``torch.nn.Linear``, so the saved weights load into the timm network as it is (prediction
    and export need no LoRA code).

    Args:
        base: the pretrained layer (frozen).
        rank: the rank of the update.
    """

    def __init__(self, base: Any, rank: int) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = LORA_ALPHA / rank
        self.down = torch.nn.Linear(base.in_features, rank, bias=False)
        self.up = torch.nn.Linear(rank, base.out_features, bias=False)
        torch.nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        torch.nn.init.zeros_(self.up.weight)
        for param in self.base.parameters():
            param.requires_grad = False

    def forward(self, values: Any) -> Any:
        """Apply the layer.

        Args:
            values: the input.

        Returns:
            The output of the base layer plus the low-rank update.
        """
        return self.base(values) + self.up(self.down(values)) * self.scale

    def merged(self) -> Any:
        """Fold the update into a plain linear layer.

        Returns:
            A ``torch.nn.Linear`` with the same output as this layer.
        """
        layer = torch.nn.Linear(
            self.base.in_features, self.base.out_features, bias=self.base.bias is not None
        )
        with torch.no_grad():
            layer.weight.copy_(self.base.weight + self.scale * (self.up.weight @ self.down.weight))
            if self.base.bias is not None:
                layer.bias.copy_(self.base.bias)
        return layer.to(self.base.weight.device)


class Family:
    """The fine-tuning worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        self.params: dict[str, Any] = spec.get("params") or {}
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.model_name = str(component.get("model", ""))
        self.weights = component.get("weights")
        self.size = int(self.params.get("image_size") or component.get("size") or 224)
        self.mean = np.asarray(component.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        self.std = np.asarray(component.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(self.params.get("seed", spec.get("seed") or 0))
        self.batch_size = max(1, int(self.params.get("batch_size", 16)))
        self.batches = _memory.Batches(self.batch_size, self.device)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.classes: list[str] = [str(name) for name in self.inputs.get("classes") or []]
        self.model: Any = None

    # --- network --------------------------------------------------------------------------------------

    def is_vit(self) -> bool:
        """Tell whether the network is a vision transformer (it needs the input size at build time).

        Returns:
            True for a ``vit_`` model.
        """
        return self.model_name.startswith("vit_")

    def build(self, classes: int, pretrained: bool) -> Any:
        """Build the network on the device.

        Args:
            classes: outputs of the head (0: no head, the embedding).
            pretrained: load the cached pretrained weights (the head is new).

        Returns:
            The model.

        Raises:
            FileNotFoundError: if the pretrained weights file is missing.
        """
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        options: dict[str, Any] = {"num_classes": classes}
        if self.is_vit():
            options.update(img_size=self.size, global_pool="token")
        if pretrained and not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            options.update(pretrained=True, pretrained_cfg_overlay={"file": str(self.weights)})
        else:
            options["pretrained"] = False
        return timm.create_model(self.model_name, **options).to(self.device)

    def load_trained(self) -> Any:
        """Build the network and load the fine-tuned weights of ``inputs.weights``.

        Returns:
            The model in evaluation mode.
        """
        model = self.build(len(self.classes), pretrained=False)
        state = torch.load(str(self.inputs["weights"]), map_location=self.device, weights_only=True)
        model.load_state_dict(state)
        return model.eval()

    def freeze(self, model: Any, unfrozen: int) -> list[str]:
        """Freeze the network except the head, the last ``unfrozen`` blocks and the layers after them.

        Args:
            model: the model.
            unfrozen: how many of the last blocks are trained (0: only the head; as many as the network has:
                everything).

        Returns:
            The names of the trained parameters.
        """
        blocks = list(model.blocks) if hasattr(model, "blocks") else []
        everything = unfrozen >= len(blocks)
        trained_blocks = {id(block) for block in blocks[len(blocks) - unfrozen :]} if unfrozen else set()
        trained_params = {
            id(param) for block in blocks if id(block) in trained_blocks for param in block.parameters()
        }
        head = {id(param) for param in model.get_classifier().parameters()}
        names: list[str] = []
        for name, param in model.named_parameters():
            after_blocks = unfrozen > 0 and name.split(".")[0] in NORM_NAMES
            param.requires_grad = (
                everything or id(param) in head or id(param) in trained_params or after_blocks
            )
            if param.requires_grad:
                names.append(name)
        return names

    def add_lora(self, model: Any, rank: int) -> list[str]:
        """Freeze the network and give the attention layers of every block a trained low-rank update.

        Args:
            model: the model (a timm ViT: ``blocks[i].attn.qkv`` and ``.proj``).
            rank: the rank of the updates.

        Returns:
            The names of the trained parameters: the updates, the head and the final norm.

        Raises:
            ValueError: if the network has no attention blocks.
        """
        blocks = list(model.blocks) if hasattr(model, "blocks") else []
        if not blocks:
            raise ValueError(f"LoRA needs a vision transformer, not {self.model_name}")
        for param in model.parameters():
            param.requires_grad = False
        for block in blocks:
            for name in LORA_LAYERS:
                setattr(block.attn, name, LoraLinear(getattr(block.attn, name), rank).to(self.device))
        for param in model.get_classifier().parameters():
            param.requires_grad = True
        for name in FINAL_NORMS:
            layer = getattr(model, name, None)
            if isinstance(layer, torch.nn.Module):
                for param in layer.parameters():
                    param.requires_grad = True
        return [name for name, param in model.named_parameters() if param.requires_grad]

    def merge_lora(self, model: Any) -> None:
        """Fold every LoRA update into its layer, so the state dict is the plain timm one.

        Args:
            model: the model.
        """
        for block in list(getattr(model, "blocks", [])):
            attention = getattr(block, "attn", None)  # a CNN (EfficientNet) has blocks without attention
            for name in LORA_LAYERS:
                layer = getattr(attention, name, None)
                if isinstance(layer, LoraLinear):
                    setattr(attention, name, layer.merged())

    def prepare_training(self, model: Any) -> list[str]:
        """Choose what trains: LoRA updates or the last blocks, as ``params.method`` says.

        Args:
            model: the model.

        Returns:
            The names of the trained parameters.
        """
        if str(self.params.get("method", "")) == LORA:
            return self.add_lora(model, int(self.params.get("lora_rank", 8)))
        return self.freeze(model, int(self.params.get("unfrozen_blocks", 2)))

    def tensor(self, views: np.ndarray) -> Any:
        """Normalise float images and put them on the device, channels first.

        Args:
            views: float32 ``(n, size, size, 3)`` on a 0 to 1 scale.

        Returns:
            A float32 tensor ``(n, 3, size, size)``.
        """
        scaled = (views - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(scaled.transpose(0, 3, 1, 2))).to(self.device)

    def scores(self, model: Any, pixels: np.ndarray, batch_size: int, session: Any, phase: str) -> np.ndarray:
        """Give the softmax scores of images.

        Args:
            model: the model.
            pixels: uint8 ``(n, size, size, 3)``.
            batch_size: images per batch.
            session: the protocol session (progress and cancel).
            phase: the name of the progress phase.

        Returns:
            float32 ``(n, classes)``; fewer rows when cancelled.
        """
        model.eval()
        parts: list[np.ndarray] = []
        total = len(pixels)
        with torch.inference_mode():
            for start in range(0, total, batch_size):
                if session.cancelled():
                    break
                batch = pixels[start : start + batch_size].astype(np.float32) / np.float32(EIGHT_BITS)
                logits = model(self.tensor(batch)).float()
                parts.append(torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32))
                session.progress(phase, min(total, start + batch_size), total)
        return np.concatenate(parts) if parts else np.zeros((0, len(self.classes)), dtype=np.float32)

    def write_scores(self, name: str, ids: list[str], scores: np.ndarray) -> None:
        """Write the scores of images as ``<name>.npy`` and their ids as ``<name>.ids.json``.

        Args:
            name: the file stem.
            ids: the image ids.
            scores: float32 ``(len(ids), classes)``.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.out_dir / f"{name}.npy", scores.astype(np.float32))
        _embedding.write_atomic(self.out_dir / f"{name}.ids.json", json.dumps(ids).encode("utf-8"))

    # --- training -------------------------------------------------------------------------------------

    def draw(self, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Choose the order of the training images of one epoch.

        Args:
            labels: the class index of each training image.
            rng: the random generator.

        Returns:
            ``len(labels)`` indices: balanced by class (with replacement) or a permutation.
        """
        if not bool(self.params.get("balanced_sampling", True)):
            return rng.permutation(len(labels))
        counts = np.bincount(labels, minlength=len(self.classes)).astype(np.float64)
        weights = 1.0 / counts[labels]
        return rng.choice(len(labels), size=len(labels), replace=True, p=weights / weights.sum())

    def optimizer(self, model: Any) -> Any:
        """Build AdamW with a faster head.

        Args:
            model: the model (frozen parts excluded).

        Returns:
            The optimizer.
        """
        rate = float(self.params.get("learning_rate", 3e-4))
        head = {id(param) for param in model.get_classifier().parameters()}
        body = [param for param in model.parameters() if param.requires_grad and id(param) not in head]
        groups = [
            {"params": [param for param in model.get_classifier().parameters()], "lr": rate * HEAD_LR_FACTOR}
        ]
        if body:
            groups.append({"params": body, "lr": rate})
        return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)

    def train_mode(self, model: Any) -> None:
        """Put the model in training mode, but keep the batch norms of frozen layers in evaluation mode.

        Args:
            model: the model.
        """
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                if not any(param.requires_grad for param in module.parameters()):
                    module.eval()

    def class_numbers(self, items: list[dict[str, Any]]) -> np.ndarray:
        """Give the class number of every labelled image.

        Args:
            items: the images, each with its ``label``.

        Returns:
            ``(n,)`` int64, the place of each label in ``classes``.
        """
        index = {name: number for number, name in enumerate(self.classes)}
        return np.array([index[str(item["label"])] for item in items], dtype=np.int64)

    def save_weights(self, model: Any) -> None:
        """Write the weights of the network into ``weights/model.pt``.

        Args:
            model: the network, its LoRA merged.
        """
        weights = self.out_dir / WEIGHTS_FILE
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), str(weights))

    def train_epoch(
        self,
        model: Any,
        step: tuple[Any, Any],
        data: tuple[np.ndarray, np.ndarray],
        epoch: tuple[int, int],
        rng: np.random.Generator,
        session: Any,
    ) -> list[float]:
        """Learn from one epoch of augmented batches, drawn class-balanced.

        Args:
            model: the network.
            step: the optimiser and the loss function.
            data: the training pixels and their class numbers.
            epoch: the epoch (from 1) and the epochs of the training, for the progress.
            rng: the random generator of the draw and the augmentation.
            session: the protocol session (cancel and progress).

        Returns:
            The loss of every batch; it stops early when the job is cancelled.
        """
        pixels, labels = data
        level = str(self.params.get("augmentation", "light"))
        rotations = bool(self.params.get("rotations", False))
        self.train_mode(model)
        order = self.draw(labels, rng)
        losses: list[float] = []
        for chosen in self.batches.of(order):
            if session.cancelled():
                break
            views = np.stack([augment(pixels[item], rng, level, rotations) for item in chosen])
            losses.extend(self.batches.run(self.learn_batch, session, model, step, views, labels[chosen]))
            session.progress("train", *self.batches.progress(epoch[0], epoch[1]))
        return losses

    def learn_batch(self, model: Any, step: tuple[Any, Any], views: np.ndarray, classes: np.ndarray) -> float:
        """Take one optimiser step on a batch.

        Args:
            model: the network.
            step: the optimiser and the loss function.
            views: the augmented images ``(N, size, size, 3)``.
            classes: their class numbers.

        Returns:
            The loss of the batch.
        """
        optimizer, loss_of = step
        optimizer.zero_grad(set_to_none=True)
        loss = loss_of(model(self.tensor(views)), torch.from_numpy(classes).to(self.device))
        loss.backward()
        optimizer.step()
        return float(loss.detach().cpu())

    def score_targets(self, model: Any, session: Any) -> tuple[int, int]:
        """Write the scores of ``inputs.predict`` into ``scores.jsonl``.

        Args:
            model: the network.
            session: the protocol session.

        Returns:
            ``(predicted, skipped)``: the images scored and the unreadable ones.
        """
        items = list(self.inputs.get("predict") or [])
        kept, pixels = load_pixels(items, self.size, session)
        scores = self.scores(model, pixels, self.batch_size, session, "predict")
        self.write_scores("scores", [str(item["id"]) for item in kept][: len(scores)], scores)
        return len(scores), len(items) - len(kept)

    def fit(self, session: Any) -> dict[str, Any]:
        """Fine-tune, keep the best epoch, write the weights and the scores.

        Args:
            session: the protocol session.

        Returns:
            ``{epochs_run, best_epoch, history, validation, trained, seconds, train_seconds, predict_seconds,
            predicted, skipped, device, torch, timm, weights}``.
        """
        started = time.perf_counter()
        _memory.cap(self.device)
        train, train_pixels = load_pixels(list(self.inputs.get("train") or []), self.size, session)
        valid, valid_pixels = load_pixels(list(self.inputs.get("validation") or []), self.size, session)
        train_y, valid_y = self.class_numbers(train), self.class_numbers(valid)
        epochs = int(self.params.get("epochs", 10))
        patience = int(self.params.get("patience", 0))
        rng = np.random.default_rng(self.seed)
        model = self.build(len(self.classes), pretrained=True)
        trained = self.prepare_training(model)
        optimizer = self.optimizer(model)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        loss_of = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
        parts = {"model": model, "optimizer": optimizer, "schedule": schedule}
        resumable = _checkpoint.Resumable(self.out_dir, parts, batches=self.batches, inputs=self.inputs)
        saved = resumable.restore(session)
        if "rng" in saved["extra"]:  # the draw and the augmentation go on as in one run
            rng.bit_generator.state = saved["extra"]["rng"]
        history: list[dict[str, Any]] = list(saved["history"])
        best: tuple[float, int, dict[str, Any]] | None = saved["best"]
        session.log(f"{self.model_name}: {len(trained)} trained tensors, {len(train)} + {len(valid)} images")
        for epoch in range(epochs + 1 if saved["over"] else saved["epoch"] + 1, epochs + 1):
            if session.cancelled():
                break
            epoch_start = time.perf_counter()
            losses = self.train_epoch(
                model, (optimizer, loss_of), (train_pixels, train_y), (epoch, epochs), rng, session
            )
            if session.cancelled():
                break
            schedule.step()
            valid_scores = self.scores(model, valid_pixels, self.batch_size, session, "validate")
            f1, accuracy = macro_f1(valid_y, np.argmax(valid_scores, axis=1), len(self.classes))
            metrics = {
                "loss": round(float(np.mean(losses)) if losses else 0.0, 5),
                "val_macro_f1": round(f1, 5),
                "val_accuracy": round(accuracy, 5),
                "seconds": round(time.perf_counter() - epoch_start, 2),
            }
            history.append({"epoch": epoch, **metrics})
            session.epoch(epoch, epochs, metrics)
            if best is None or f1 > best[0]:
                best = (f1, epoch, copy.deepcopy(model.state_dict()))
            stop = bool(patience and epoch - best[1] >= patience)
            resumable.save(epoch, history, best, stop or epoch == epochs, rng=rng.bit_generator.state)
            if stop:
                session.log(f"early stop at epoch {epoch}: no better macro-F1 since epoch {best[1]}")
                break
        train_seconds = time.perf_counter() - started
        if best is None or session.cancelled():
            return {"epochs_run": len(history), "history": history, "trained": False}
        model.load_state_dict(best[2])
        self.merge_lora(model)
        self.save_weights(model)
        resumable.clear()
        predict_start = time.perf_counter()
        valid_scores = self.scores(model, valid_pixels, self.batch_size, session, "validate")
        self.write_scores("validation", [str(item["id"]) for item in valid], valid_scores)
        predicted, _ = self.score_targets(model, session)
        f1, accuracy = macro_f1(valid_y, np.argmax(valid_scores, axis=1), len(self.classes))
        return {
            "epochs_run": len(history),
            "best_epoch": best[1],
            "history": history,
            "validation": {"macro_f1": round(f1, 5), "accuracy": round(accuracy, 5), "n": len(valid)},
            "trained": True,
            "trained_tensors": len(trained),
            "train_n": len(train),
            "predicted": predicted,
            "seconds": round(time.perf_counter() - started, 2),
            "train_seconds": round(train_seconds, 2),
            "predict_seconds": round(time.perf_counter() - predict_start, 2),
            "device": self.device,
            "torch": torch.__version__,
            "timm": timm.__version__,
            "weights": WEIGHTS_FILE,
        }

    # --- the other operations -------------------------------------------------------------------------

    def predict(self, session: Any) -> dict[str, Any]:
        """Write the scores of ``inputs.predict`` with the fine-tuned weights.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, seconds, device}``.
        """
        started = time.perf_counter()
        predicted, skipped = self.score_targets(self.load_trained(), session)
        return {
            "predicted": predicted,
            "skipped": skipped,
            "seconds": round(time.perf_counter() - started, 2),
            "device": self.device,
        }

    def export(self, session: Any) -> dict[str, Any]:
        """Write ``model.onnx`` and check it with ONNX Runtime when it is installed.

        Args:
            session: the protocol session.

        Returns:
            ``{file, bytes, opset, check, check_reason, max_difference}``; ``check`` is ``passed``,
            ``failed`` or ``skipped``.
        """
        model = self.load_trained()
        example = torch.from_numpy(
            np.random.default_rng(self.seed).standard_normal((2, 3, self.size, self.size)).astype(np.float32)
        ).to(self.device)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        target = self.out_dir / "model.onnx"
        session.progress("export", 0, 2)
        torch.onnx.export(
            model,
            (example,),
            str(target),
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=ONNX_OPSET,
            dynamo=False,
        )
        session.progress("export", 1, 2)
        result: dict[str, Any] = {"file": target.name, "bytes": target.stat().st_size, "opset": ONNX_OPSET}
        if importlib.util.find_spec("onnxruntime") is None:  # optional: the check is skipped without it
            session.progress("export", 2, 2)
            return {**result, "check": "skipped", "check_reason": "onnxruntime is not installed"}
        onnxruntime = importlib.import_module("onnxruntime")
        runtime = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        exported = runtime.run(["logits"], {"image": example.cpu().numpy()})[0]
        with torch.inference_mode():
            expected = model(example).float().cpu().numpy()
        difference = float(np.max(np.abs(exported - expected)))
        session.progress("export", 2, 2)
        return {
            **result,
            "check": "passed" if difference <= ONNX_TOLERANCE else "failed",
            "check_reason": "",
            "max_difference": difference,
        }

    def self_check(self, session: Any) -> dict[str, Any]:
        """Run one training step and one prediction on random images with random weights.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.random_weights = True
        self.size = SELF_CHECK_SIZE if not self.is_vit() else self.size
        model = self.build(2, pretrained=False)
        if str(self.params.get("method", "")) == LORA:
            self.add_lora(model, 2)
        else:
            self.freeze(model, 1)
        optimizer = self.optimizer(model)
        rng = np.random.default_rng(self.seed)
        views = rng.random((2, self.size, self.size, 3), dtype=np.float32)
        self.train_mode(model)
        loss: Any = torch.nn.functional.cross_entropy(  # Any: some torch releases leave backward untyped
            model(self.tensor(views)), torch.tensor([0, 1]).to(self.device)
        )
        loss.backward()
        optimizer.step()
        scores = self.scores(model, (views * EIGHT_BITS).astype(np.uint8), 2, session, "self_check")
        checks = []
        if scores.shape == (2, 2):
            checks.append("shape")
        if np.allclose(scores.sum(axis=1), 1.0, atol=1e-4):
            checks.append("softmax")
        if np.isfinite(float(loss.detach().cpu())):
            checks.append("loss")
        return {"ok": len(checks) == 3, "checks": checks}
