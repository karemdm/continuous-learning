# Classification

The class of the whole image (one or several classes per image). Data: `image_classes`. Primary metric: macro-F1
(balanced accuracy, per-class recall and coverage vs accuracy also reported).

## Approaches

| Approach | When | Cost |
|---|---|---|
| `memory` (default) | from 1 label per class; the live loop | embeddings once per image; head refit in milliseconds |
| `finetune` | from about 50 to 100 images per class, when the memory stops improving | minutes on GPU; on CPU minutes to hours, warned |

## Families

| Family id | Network | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `cls-memory-dinov2` | DINOv2 + automatic head | Apache-2.0 code and weights [Fact] | ViT-S/14 22 M, about 90 MB; ViT-B/14 86 M, about 350 MB; ViT-L/14 about 1.2 GB; `reg4` variants | good / good | 224, 448, 672 px (multiples of 14); optional 2x2 tiling + global | yes (backbone + head fused) | proven | planned |
| `cls-memory-siglip2` | SigLIP 2 vision tower + automatic head | Apache-2.0 [Fact] | B/16 about 86 M [Fact]; weights size [Estimate: about 350 MB] | fair / good | 224 or 256 px per checkpoint [Verify] | yes [Verify] | practical | planned |
| `cls-memory-timm` | ConvNeXt or EfficientNet (timm, ImageNet weights) + automatic head | timm code Apache-2.0; weights per checkpoint [Verify] | ConvNeXt-T about 28 M; EfficientNet-B0 about 5 M [Estimate] | good / good | 224 to 384 px | yes | practical | planned |
| `cls-memory-dinov3` | DINOv3 + automatic head | DINOv3 License, gated [Fact] | ViT-S/16 21 M, S+/16 29 M, ConvNeXt-T 29 M [Fact] | good / good | multiples of 16 | yes [Verify] | proven (paper) | planned |
| `cls-finetune-timm` | ConvNeXt or EfficientNet fine-tuned | as `cls-memory-timm` | same | slow / good | 224 to 384 px | yes | practical | planned |
| `cls-finetune-dinov2` | DINOv2 last blocks or LoRA + linear head | Apache-2.0 | ViT-S/14, ViT-B/14 | slow (S only) / good | 224, 448 | yes | practical | planned |

The automatic head (all `memory` families): prototype (1 to 3 examples per class), ridge on random features (from 3
per class, M = 1000 by default), logistic regression for comparison; chosen by group cross-validation on the support.
It runs in the core (NumPy), so a memory family only needs a worker for `embed`. Novelty ("Don't know") is the k-NN
distance to the support in the same embedding space.

## Parameters

| Parameter | Families | Default | Notes |
|---|---|---|---|
| `variant` | all | GPU ViT-B/14, CPU ViT-S/14 | |
| `resolution` | all | 224 | 448 or tiling for small defects that a resize erases; changes `extractor_fp` |
| `tiling` | memory | off | 5 views, max-pooling of per-tile scores; 5x the embedding cost |
| `head` | memory | `auto` | `prototype`, `ridge_rp`, `logistic` |
| `rp_dims` | memory | 1000 | fixed after `bench` |
| `epochs`, `lr`, `unfrozen_blocks` / `lora_rank`, `batch` | finetune | 20, family default, 2 / 8, by memory | CPU defaults are smaller |

## Recommended family

| Device | Rule |
|---|---|
| GPU | `cls-memory-dinov2` ViT-B/14 at 224 px; recommend `cls-finetune-dinov2` (ViT-B, LoRA) once every class has about 50 support images and the last two memory versions showed "No clear difference" |
| CPU | `cls-memory-dinov2` ViT-S/14 at 224 px; fine-tuning only offered with the time estimate |

## Continual learning

Memory: each new label adds a row; a new class adds a column; the head is recomputed from scratch. Fine-tune:
periodic, full replay of the support, warm start from the parent of the same family and variant; class added at any
time.

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).
