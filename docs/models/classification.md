# Classification

The class of the whole image (one or several classes per image). Data: `image_classes`. Primary metric: macro-F1
(balanced accuracy, per-class recall and coverage vs accuracy also reported).

## Backbone and embeddings

The shared part every `memory` family uses: the **component** `dinov2` (`ml/components/dinov2.json`) and the
**embed job**. The family `cls-memory-dinov2` (next section) is built on it.

| Variant | timm model | Size of the embedding | Weights (pinned) | Default on |
|---|---|---|---|---|
| ViT-S/14 (`vits14`, `dinov2-s`) | `vit_small_patch14_dinov2.lvd142m` | 384 | 88 MB, `model.safetensors`, Apache-2.0 | CPU |
| ViT-B/14 (`vitb14`, `dinov2-b`) | `vit_base_patch14_dinov2.lvd142m` | 768 | 346 MB, `model.safetensors`, Apache-2.0 | CUDA, MPS |

- **Input**: the whole image resized to 224 x 224 px by default (448 or 672 on request, multiples of 14), bicubic,
  nothing cropped, so a defect near the border is not cut away; 8-bit RGB after the EXIF orientation; ImageNet mean
  and std. All of it is in the extractor fingerprint, so changing it gives a new cache.
- **Embedding**: the CLS token after the last norm, fp32, L2-normalised. DINOv2 trains its image-level objective
  on the CLS token and its paper measures k-NN and linear classifiers on it; mean-pooled patches favour average
  texture and layout and are left to the dense heads.
- **Weights**: downloaded once into the workspace (`cache/weights/`) from a pinned commit, checked against their
  SHA-256, and only with consent (`weights_consent_required` carries the size and licence to show first).
- **Embed job** (`POST /api/projects/{id}/ml/embed`): runs on the lane of its device, embeds only the images of the
  project not cached yet, commits a segment every 4 batches (a cancel keeps them), then groups near-duplicates
  ([evaluation.md](evaluation.md#5-near-duplicate-groups-in-practice)). `GET /api/projects/{id}/ml/embeddings`
  gives the counts, the extractor and the size of the cache.
- **Speed**: `continuous-learning bench` measures images per second and the peak RAM of the worker on the
  computer in use and records them in the workspace; the interface will read them from there.

## The family `cls-memory-dinov2` (available)

Learning from examples: the embeddings above are frozen and a light head is fitted on the examples in the server,
in NumPy only (`ml/heads.py`; the core never imports torch). The job `learn_and_suggest` (`ml/learn.py`) runs on
the light lane.

**Examples (the support).** Labels a person made, corrected or confirmed. Never a reference label, never a guess
of a model, and `accepted_batch` only when the project opted in. The learning needs at least two classes with two
examples each; any other class with one example is still used (prototype head).

**Heads** (every one gives a score per class, the largest is the answer):

| Head | What it computes |
|---|---|
| `prototype` | cosine to the normalised mean of each class; works from one example per class |
| `ridge` | ridge regression to the one-hot classes, closed form in float64 solved with a Cholesky factorisation (dual form when there are fewer examples than dimensions), unpenalised intercept; `lambda` from 1e-3 to 1e3 chosen by leave-one-out, which is exact in closed form (`e_i / (1 - H_ii)`) |
| `knn` | the `k = min(5, smallest class - 1)` most similar examples vote with the weight `max(cosine, 0)` |

**Automatic choice.** Ridge, always, unless every class has at least 10 examples: only then the head with the best
leave-one-out accuracy on the support wins (a tie goes to the simpler: prototype, ridge, k-NN). With fewer examples
the comparison is noise and loses accuracy against plain ridge. `lambda` is chosen by leave-one-out when every class
has two examples and is 1 below that. The leave-one-out accuracy of every head is still kept in the card.
Nothing is random: the same examples give the same head and the same answers.

**Images without orientation.** The option "Images have no orientation" (per type, off by default; learn body
`no_orientation`, and `symmetries` 4 or 8) is for textures, parts and microscopy, not for natural scenes. The
embedding of every image, examples and queries alike, is the normalised mean of the embeddings of its 4 rotations
(0, 90, 180, 270 degrees) or of its 8 symmetries (also the mirror images). The size of the embedding does not
change; the cost is 4 or 8 passes of the network per image, once, because the vectors are cached. The option is
part of the extractor fingerprint, so the plain and the rotation-averaged embeddings of a project live side by side
in the cache and switching never recomputes the other one. The card records it as `extractor.views` (1, 4 or 8).

**Levels** (never a percentage). For each image: the best class, its score, the margin to the second best and a level.

- *Don't know*: the mean cosine distance to its 3 nearest examples is above a threshold calibrated on the
  support: the same distance of each example to the *others* (leave one out), 95th percentile, times 1.1. It exists
  only when every class has at least 5 examples.
- *Likely*: the margin is at least a threshold calibrated by leave-one-out on the support so that the Likely answers
  are right about 90% of the time. The leave-one-out answers are ordered by margin and the threshold is the smallest
  margin from which the lower confidence bound (Wilson, 0.75 standard errors) of the share of right answers, counted
  from the largest margins down, is still at least 90%, with at least 10 answers above it. The bound is used, not
  the raw share, because the point where a noisy curve last touches 90% is a lucky one that would deliver less on
  new images. With fewer than 30 examples nothing is Likely and the card says why (`head.likely.status`:
  `calibrated`, `too_few_examples` or `unreachable`; with `loo_answers` and `loo_precision`). The real share of
  right answers among the Likely ones is measured on the reference images (`measure.likely.accuracy`) and is what to
  trust, not the leave-one-out figure.
  The 0.75 was chosen on a texture dataset (Magnetic Tile, 5 classes, 40 random supports at 10, 20 and 30 examples
  per class, the rest of the images as the reference): the share of right answers among the Likely ones was 0.91,
  0.92 and 0.90, against 0.88, 0.89 and 0.88 for the raw share of the leave-one-out answers. It is a target, not a
  guarantee: a class that has no example yet is answered with confidence by the classes that exist, so the real
  precision of Likely falls while a class is still missing.
- *Uncertain*: everything else, and every answer while a class has a single example.

**What the job writes.** The embeddings are read first (the job `ml_embed` queues the learning when it finishes, and
asks for the consent to download the weights the first time). Every image nobody labeled gets a suggestion in the
`suggestions` of its label file: class, score, level, margin, the three best classes and the three nearest
examples; labels, provenance and `rev` are never touched. The card `models/m<N>/card.json` of the project (family,
head and its thresholds, examples per class, the fingerprint of the support, the numbers measured) is written once
and never changed; learning again after new labels makes the next card and replaces the suggestions.

**Accepting.** `POST .../suggestions/{image}/accept` turns the suggestion into a `confirmed` label; a class chosen
over a suggestion is `corrected` (`PUT .../labels/{image}` with `source: corrected`); both count as examples at the
next learning.

## Approaches

| Approach | When | Cost |
|---|---|---|
| `memory` (default) | from 1 label per class; the live loop | embeddings once per image; head refit in milliseconds |
| `finetune` | from about 50 to 100 images per class, when the memory stops improving | minutes on GPU; on CPU minutes to hours, warned |

## Families

| Family id | Network | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `cls-memory-dinov2` | DINOv2 + automatic head (prototype, ridge, k-NN) | Apache-2.0 code and weights [Fact] | ViT-S/14 22 M, 88 MB; ViT-B/14 86 M, 346 MB (the backbone above); ViT-L/14 about 1.2 GB; `reg4` variants | good / good | 224, 448, 672 px (multiples of 14); optional 2x2 tiling + global | yes (backbone + head fused) | proven | available |
| `cls-memory-siglip2` | SigLIP 2 vision tower + automatic head | Apache-2.0 [Fact] | B/16 about 86 M [Fact]; weights size [Estimate: about 350 MB] | fair / good | 224 or 256 px per checkpoint [Verify] | yes [Verify] | practical | planned |
| `cls-memory-timm` | ConvNeXt or EfficientNet (timm, ImageNet weights) + automatic head | timm code Apache-2.0; weights per checkpoint [Verify] | ConvNeXt-T about 28 M; EfficientNet-B0 about 5 M [Estimate] | good / good | 224 to 384 px | yes | practical | planned |
| `cls-memory-dinov3` | DINOv3 + automatic head | DINOv3 License, gated [Fact] | ViT-S/16 21 M, S+/16 29 M, ConvNeXt-T 29 M [Fact] | good / good | multiples of 16 | yes [Verify] | proven (paper) | planned |
| `cls-finetune-timm` | ConvNeXt or EfficientNet fine-tuned | as `cls-memory-timm` | same | slow / good | 224 to 384 px | yes | practical | planned |
| `cls-finetune-dinov2` | DINOv2 last blocks or LoRA + linear head | Apache-2.0 | ViT-S/14, ViT-B/14 | slow (S only) / good | 224, 448 | yes | practical | planned |

The automatic head (all `memory` families): ridge, and the best of prototype, ridge and k-NN by leave-one-out when
every class has at least 10 examples (see the family above). It runs in the core (NumPy), so a memory family only needs a worker for `embed`. Novelty ("Don't know") is the k-NN
distance to the support in the same embedding space.

## Parameters

| Parameter | Families | Default | Notes |
|---|---|---|---|
| `variant` | all | GPU ViT-B/14, CPU ViT-S/14 | |
| `resolution` | all | 224 | 448 or tiling for small defects that a resize erases; changes `extractor_fp` |
| `tiling` | memory | off | 5 views, max-pooling of per-tile scores; 5x the embedding cost |
| `head` | memory | `auto` | `prototype`, `ridge`, `knn` |
| `no_orientation` | memory | off | on for images without an "up" (textures, parts): embeddings averaged over rotations |
| `symmetries` | memory | 4 | 4 rotations, or 8 with the mirror images; only with `no_orientation`; changes `extractor_fp` |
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
