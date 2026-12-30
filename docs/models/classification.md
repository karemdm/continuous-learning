# Classification

The class of the whole image (one or several classes per image). Data: `image_classes`. Primary metric: macro-F1
(balanced accuracy, per-class recall, precision and F1 and coverage vs accuracy also reported).

## Backbone and embeddings

The shared part every `memory` family uses: a backbone **component** (`ml/components/<id>.json`) and the
**embed job**. The family `cls-memory-dinov2` (next section) is built on the component `dinov2`; the component
`siglip2`, `dinov3`, `pe`, `bioclip` and `tips` are further backbones with the same contract.

| Component | Variant | timm model | Size of the embedding | Weights (pinned) | Default on |
|---|---|---|---|---|---|
| `dinov2` | ViT-S/14 (`vits14`, `dinov2-s`) | `vit_small_patch14_dinov2.lvd142m` | 384 | 88 MB, `model.safetensors`, Apache-2.0 | CPU |
| `dinov2` | ViT-B/14 (`vitb14`, `dinov2-b`) | `vit_base_patch14_dinov2.lvd142m` | 768 | 346 MB, `model.safetensors`, Apache-2.0 | CUDA, MPS |
| `dinov3` | ViT-S/16 (`vits16`, `dinov3-s`) | `vit_small_patch16_dinov3.lvd1689m` | 384 | 86 MB, `model.safetensors`, DINOv3 License (custom, accepted for non-commercial use) [Fact: model card of `timm/vit_small_patch16_dinov3.lvd1689m`] | CPU, CUDA, MPS |
| `siglip2` | ViT-B/16 (`vitb16`, `siglip2-b`) | `vit_base_patch16_siglip_224.v2_webli` (SigLIP 2 image tower) | 768 | 372 MB, `model.safetensors`, Apache-2.0 [Fact: model card of `timm/vit_base_patch16_siglip_224.v2_webli`] | CPU, CUDA, MPS |
| `pe` | ViT-T/16 (`vit-t384`, `pe-t`) | `vit_pe_core_tiny_patch16_384.fb` (Perception Encoder Core image tower) | 192 | 25 MB, `model.safetensors`, Apache-2.0 [Fact: model card of `timm/vit_pe_core_tiny_patch16_384.fb`] | |
| `pe` | ViT-S/16 (`vit-s384`, `pe-s`) | `vit_pe_core_small_patch16_384.fb` | 384 | 95 MB, `model.safetensors`, Apache-2.0 [Fact: model card of `timm/vit_pe_core_small_patch16_384.fb`] | CPU, CUDA, MPS |
| `pe` | ViT-B/16 (`vit-b224`, `pe-b`) | `vit_pe_core_base_patch16_224.fb` | 768 | 375 MB, `model.safetensors`, Apache-2.0 [Fact: model card of `timm/vit_pe_core_base_patch16_224.fb`] | |
| `pe` | ViT-L/14 (`vit-l336`, `pe-l`) | `vit_pe_core_large_patch14_336.fb` | 1024 | 1,269 MB, `model.safetensors`, Apache-2.0 [Fact: model card of `timm/vit_pe_core_large_patch14_336.fb`] | |
| `bioclip` | BioCLIP ViT-B/16 (`bioclip-vitb16`, `bioclip-b`) | OpenCLIP `ViT-B-16`, image tower of `imageomics/bioclip` | 512 | 599 MB, `open_clip_pytorch_model.bin` (both towers), MIT [Fact: model card of `imageomics/bioclip`] | CPU, MPS |
| `bioclip` | BioCLIP 2 ViT-L/14 (`bioclip2-vitl14`, `bioclip2-l`) | OpenCLIP `ViT-L-14`, image tower of `imageomics/bioclip-2` | 768 | 1,711 MB, `open_clip_model.safetensors` (both towers), MIT [Fact: model card of `imageomics/bioclip-2`] | CUDA |
| `tips` | TIPS S/14 (`tipsv1-s14`, `tips-s`) | vision tower of TIPS (`tips_oss_s14_highres_distilled_vision.npz`) | 384 | 88 MB, `.npz`, Apache-2.0 [Fact: github.com/google-deepmind/tips] | CPU, MPS |
| `tips` | TIPSv2 B/14 (`tipsv2-b14`, `tipsv2-b`) | vision tower of TIPSv2 (`tips_v2_oss_b14_vision.npz`) | 768 | 345 MB, `.npz`, Apache-2.0 [Fact: model card of `google/tipsv2-b14`] | |
| `tips` | TIPSv2 L/14 (`tipsv2-l14`, `tipsv2-l`) | vision tower of TIPSv2 (`tips_v2_oss_l14_vision.npz`) | 1024 | 1,216 MB, `.npz`, Apache-2.0 [Fact: model card of `google/tipsv2-l14`] | CUDA |
| `convnext` | ConvNeXt-T (`tiny`, `convnext-t`) | `convnext_tiny.fb_in22k_ft_in1k` (ImageNet-22k, fine-tuned on ImageNet-1k) | 768 | 114 MB, `model.safetensors`, Apache-2.0 [Fact: model card of `timm/convnext_tiny.fb_in22k_ft_in1k`] | CPU, CUDA, MPS |
| `efficientnet` | EfficientNet-B0 (`b0`, `efficientnet-b0`) | `efficientnet_b0.ra_in1k` (ImageNet-1k) | 1280 | 21 MB, `model.safetensors`, Apache-2.0 [Fact: model card of `timm/efficientnet_b0.ra_in1k`] | CPU, CUDA, MPS |

- **Input**: the whole image resized to 224 x 224 px by default, bicubic, nothing cropped, so a defect near the
  border is not cut away; 8-bit RGB after the EXIF orientation. DINOv2: 448 or 672 on request (multiples of 14),
  ImageNet mean and std. SigLIP 2: 224 only (the checkpoint has a fixed input size), mean and std 0.5. Perception Encoder Core: the
  size of its variant only (384 for ViT-T and ViT-S, 224 for ViT-B, 336 for ViT-L; the variant says it in its
  `config`), mean and std 0.5.
  ConvNeXt-T: 224, 288 or 384; EfficientNet-B0: 224 or 448; both with the ImageNet mean and std. All of it,
  the component included, is in the extractor fingerprint, so changing it gives a new cache and the vectors of
  two backbones never mix.
- **Embedding**: fp32, L2-normalised, pooled as the component file says (`output.token`). DINOv2 (`cls`): the
  CLS token after the last norm; DINOv2 trains its image-level objective on the CLS token and its paper measures
  k-NN and linear classifiers on it; mean-pooled patches favour average texture and layout and are left to the
  dense heads. SigLIP 2 and Perception Encoder Core (`map`): the attention-pooling head of the image tower, the vector the
  network aligns with the text in its training. ConvNeXt and EfficientNet (`avg`): the global average of the last feature map
  (after the final norm for ConvNeXt), the features their ImageNet classifier reads.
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
in NumPy only (`ml/embeddings/heads.py`; the core never imports torch). The job `learn_and_suggest` (`ml/learning/learn.py`) runs on
the light lane.

**Examples (the support).** Labels a person made, corrected or confirmed. Never a reference label, never a guess
of a model, never a bulk-accepted (`accepted_batch`) label. The learning needs at least two classes with two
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

**Images with no right side up.** The option "Images with no right side up" (per type, off by default; learn body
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
  margin from which the lower confidence bound (Wilson) of the share of right answers, counted from the largest
  margins down, is still at least 90%, with at least 10 answers above it. The bound is used, not
  the raw share, because the point where a noisy curve last touches 90% is a lucky one that would deliver less on
  new images. With fewer than 30 examples nothing is Likely and the card says why (`head.likely.status`:
  `calibrated`, `too_few_examples` or `unreachable`; with `loo_answers` and `loo_precision`). The real share of
  right answers among the Likely ones is measured on the reference images (`measure.likely.accuracy`) and is what to
  trust, not the leave-one-out figure.
  The thresholds are walked as two fixed sequences going down, each stopping at its first threshold that fails,
  and the lower of the two wins: the first starts at 30 answers (all right can pass, one-sided 96.5% bound,
  z = 1.812), the second at 61 (one wrong can pass, one-sided 98.5%, z = 2.17), so a single wrong answer near
  the largest margins, such as a mislabeled example, does not remove the level when the larger cut is right
  often enough. The two error rates add up to the 5% of a single one-sided 95% bound. A weaker bound would let
  10 right answers out of 10 make a threshold, which on small or shifted data delivers less than 90% on new
  images. The same rule holds for boxes; the anomaly type uses the same constants (`LIKELY_PRECISION`,
  `LIKELY_Z`, `LIKELY_MIN_ANSWERS`). It is a target, not a guarantee: a class that has no example yet is
  answered with confidence by the classes that exist, so the real precision of Likely falls while a class is still missing.
- *Uncertain*: everything else, and every answer while a class has a single example.

**What the job writes.** The embeddings are read first (the job `ml_embed` queues the learning when it finishes, and
asks for the consent to download the weights the first time). Every image nobody labeled gets a suggestion in the
`suggestions` of its label file: class, score, level, margin, the three best classes and the three nearest
examples; labels, provenance and `rev` are never touched. The card `models/m<N>/card.json` of the project (family,
head and its thresholds, examples per class, the fingerprint of the support, the numbers measured) is written once
and never changed; learning again after new labels makes the next card, which replaces the suggestions only while no
version is current (a current version keeps writing them until another is made current).

**Reviewing.** `POST .../suggestions/{image}/review` answers the suggestion of an image with one op: `accept`
turns it into a `confirmed` label, `correct` with another class makes a `corrected` one, and `reject` moves the
guess to `rejected_suggestions` (it is never a negative example; the image goes back to "To label"). The server
copies the model, run, level and class of the stored suggestion into the label (`from`), so a client cannot
forge a `confirmed` label; `accepted_batch` comes only from the batch action (`batch: true`). A "Don't know" has
no class to accept or correct: a class chosen there is a plain `human` label. `POST .../suggestions/{image}/undo`
takes the last review back and the image is pending again; `POST .../suggestions/{image}/accept` is an alias of
one `accept`. `confirmed` and `corrected` count as examples at the next learning. The screen sends `run`, the
run of the suggestion it showed (`GET .../suggestions/{image}` gives it): a newer version replaces the stored
suggestion under the same id without changing `rev`, so when the runs differ the answer is refused with 409
`suggestion_changed` and nothing is written (a body without `run` is not checked). `suggestions.model` of
`GET .../labels/summary` names the version the suggestions come from (the current one, else the newest), which
is how Label knows a newer one landed. A rejected class is never
offered again for that image: the next suggestion (of a new version, or of a version made current) takes the next
class of its three best, with the margin of the next two scores and at most Uncertain, or "Don't know" with no
class when every one was rejected; the card counts these images in `rejections` (never one kept to measure).
`POST .../suggestions/{image}/forget` with `class_id` takes the rejections of a class back (`restore: true`
gives them back); they stay in `rejected_suggestions` with `forgotten_at`. Rejections never enter the support, a
head or the measure.

**Export.** `POST .../models/{n}/export` (Models > Versions, "Export to ONNX") writes a memory version as one
network: the backbone of its embeddings (the same component, variant, size and rotation averaging) followed by
the head the learning kept next to the card (`models/m<N>/head.npz`: the prototypes, the ridge weights or the
examples of the k-NN head, and the thresholds of the levels). `model.onnx` (opset 17) takes `image`, float32
`(N, 3, size, size)` after the squash resize and the mean and std of the component, and gives `scores`
`(N, classes)`, the scores of the head (the largest is the answer), and `distance` `(N,)`, the mean cosine
distance to the 3 nearest examples. `model.json` holds the classes in the order of the scores, the
preprocessing, the head, the thresholds of *Likely* (the margin) and *Don't know* (the distance) and the card.
The file answers like the app: a test compares its scores and distances with the head of the server on the same
images. A version learned before the head was kept answers `model_not_exportable`: learning again makes one
that exports. The other memory families export the same way.

**Rejections, measured.** A rejection says "not this class here" about one image; it is never a negative
example. Four ways of using it in the next learning were measured offline (`tools/eval/classification/rejections.py`, not
shipped) on the weather dataset (11 classes, 150 images per class, 1,621 after near-duplicates, DINOv2 ViT-S/14
embeddings of the app, the app's `heads.fit` with `auto`): 5 seeds, a random group-aware reference of 30% of
the near-duplicate groups, k = 5, 10 and 20 examples per class, a simulated reviewer rejecting the wrong top guess
of R = 10, 30 and 100 other images (also with a fifth of the rejections hitting a right guess), 18 settings in
all. M0 does nothing; M1 masks the rejected class for that image only; M2 lowers each class score by `w` times
the cosine to the centroid of the images rejected as that class; M3 refits the ridge with one row per rejection
whose target is 0 on the rejected column only. The macro-F1 is on the reference, as a paired difference to M0
with a group-bootstrap 95% interval.

| Method | Repeat rate | Rejected images right after relearning (mean) | Macro-F1 difference (worst; lowest bound) | Settings with a gain (bound above 0) | Likely precision (lowest) |
|---|---|---|---|---|---|
| M0 nothing | 1.000 | 0.000 | 0.0000; 0.0000 | 0 of 18 | 0.935 |
| M1 mask | 0.000 | 0.602 | 0.0000; 0.0000 | 0 of 18 | 0.935 |
| M1 + M2, w = 0.25 | 0.000 | 0.602 | -0.0104; -0.0188 | 6 of 18 | 0.932 |
| M1 + M2, w = 0.5 | 0.000 | 0.520 | -0.0400; -0.0532 | 0 of 18 | 0.912 |
| M1 + M2, w = 1 | 0.000 | 0.292 | -0.3297; -0.3515 | 0 of 18 | 0.735 |
| M1 + M3 | 0.000 | 0.611 | -0.0389; -0.0541 | 10 of 18 | 0.924 |

The rule fixed before running: M1 is adopted when its repeat rate is 0 and the lower bound of its difference is at
least -0.005 (it is 0: the reference is measured without the mask). M2 and M3 are adopted only if they beat M1
with a lower bound above 0 and never lose more than 0.005. Both gain in some settings and lose clearly in others
(M3 loses 0.039 with 5 examples per class and 100 noisy rejections; M2 with w = 0.25 loses 0.010 with 20 examples
per class and 10 rejections), so they were measured and not adopted: only the mask is used.

## The family `cls-memory-dinov3` (available)

The same learning from examples as `cls-memory-dinov2`, with the component `dinov3` as the backbone: the DINOv3
ViT-S/16 (patch 16, CLS token after the last norm, 224 x 224 by default, 448 or 672 on request). Everything after
the embedding is shared with the other memory families (the job `learn_and_suggest`, the automatic head, the
levels, the option "Images with no right side up", the measure and the card), and the embeddings live in their own
cache, so they never mix with those of another backbone.

- **Weights and licence.** The app uses the copy published by timm on the Hugging Face hub, which downloads
  without an account or a token (`gated: false`); the official `facebook/dinov3-*` repositories are gated and are
  not used. The DINOv3 License is a custom licence, recorded as `dinov3-license` (kind `custom`) in the family and
  in the card of every version; the project is research and non-commercial, so it is accepted, and the consent
  to download shows the size (86 MB) and the licence first. A family under a custom licence is never the
  recommended one.
- **Choosing it.** Models > Train, family step: "DINOv3 memory", one size (ViT-S/16, 22 M parameters). The API
  takes it in the body of `POST .../learn` (`{"family": "cls-memory-dinov3"}`).
- **Why another backbone.** DINOv3 is trained with self-supervision on a larger image set than DINOv2; whether it
  suits a dataset better is measured, not assumed: learn once with each and compare the two versions in
  Evaluate.

## The family `cls-memory-bioclip2` (available, experimental)

The same learning from examples as `cls-memory-dinov2`, with the component `bioclip` as the backbone: the image tower of
BioCLIP (ViT-B/16) or BioCLIP 2 (ViT-L/14), CLIP networks trained on TreeOfLife photos of living things. The text tower is
not used. Everything after the embedding is shared: the job `learn_and_suggest`, the examples, the automatic head, the
levels, the option "Images with no right side up", the measure on the reference labels and the card.

- **Only for biological images.** Species, insects, plants, animals (camera traps included), where generic backbones
  confuse close classes. On other kinds of image it has no advantage, so the family is experimental and is never the
  recommended one. The training data is long-tailed: well-represented species are recognised better.
- **Choosing it.** Models > Train, family step: "BioCLIP 2 memory (biology)", with two sizes: BioCLIP ViT-B/16 (86 M
  parameters, the default on CPU) and BioCLIP 2 ViT-L/14 (304 M, the default on CUDA, slow on CPU). The first learning
  asks for the consent to download the weights and shows the size and the licence first; the file holds both towers,
  so it is larger than the image tower alone.
- **Library.** The towers are built with OpenCLIP (`open_clip_torch`, in the `openclip` extra, shared with WinCLIP) from the pinned checkpoint, and
  the text tower is dropped. A `.bin` checkpoint is read as tensors only (`weights_only`), no code is run from it.
- **Input.** 224 px, the whole image squashed, the CLIP mean and std. The embedding is the projected image vector.
- **Near-duplicate groups.** Like the other CLIP-style backbones, the component file says `"near_duplicates": false`.
- **Licence.** MIT, code and weights; not gated [Fact: model cards of `imageomics/bioclip` and `imageomics/bioclip-2`].
  Sources: https://github.com/Imageomics/bioclip-2, https://huggingface.co/imageomics/bioclip-2.

## The family `cls-memory-tips` (available, experimental)

The same learning from examples as `cls-memory-dinov2`, with the component `tips` as the backbone: the image tower of
TIPS (S/14) or TIPSv2 (B/14, L/14), Google DeepMind, pretrained on images and text with masked image modelling and
synthetic captions, so its frozen features serve global and dense tasks. Only the image tower is used. Everything after
the embedding is shared: the job `learn_and_suggest`, the examples, the automatic head, the levels, the option
"Images with no right side up", the measure on the reference labels and the card.

- **Choosing it.** Models > Train, family step: "TIPS memory", with three sizes: TIPS S/14 (22 M parameters, the
  default on CPU), TIPSv2 B/14 (86 M) and TIPSv2 L/14 (303 M, the default on CUDA, slow on CPU). The first learning asks
  for the consent to download the weights (88, 345 or 1,216 MB) and shows the size and the licence first.
- **Which weights.** The vision-only checkpoints that the authors publish as `.npz` files (no text tower).
  The architecture is a compact copy in the application (`ml/workers/_tips.py`); no code from the checkpoint or from the
  model repository is run, which is why the `trust_remote_code` route of the model hub is not used.
- **Input.** 448 px by default (the published resolution; 224 on request), the whole image squashed, pixels in [0, 1]
  with no mean and std. The embedding is the first class token after the last norm.
- **Near-duplicate groups.** Like the other image-text backbones, the component file says `"near_duplicates": false`.
- **Licence.** Apache-2.0 on the code and on the weights; other materials of the project are CC-BY 4.0 [Fact: github.com/google-deepmind/tips].
  Sources: https://github.com/google-deepmind/tips, https://huggingface.co/google/tipsv2-b14.
- **Why another backbone.** A third pretraining recipe next to DINOv2 (images only) and SigLIP 2 (images and text):
  which one suits a dataset is measured, not assumed; learn once with each and compare the versions in Evaluate.

## The family `cls-memory-pe` (available)

The same learning from examples as `cls-memory-dinov2`, with the component `pe` as the backbone: the image tower of
the Perception Encoder Core (PE-Core, Meta), a CLIP-style network trained on images and text, pooled by its attention
head. Only the image tower is used. Everything after the embedding is shared: the job `learn_and_suggest`, the
examples, the automatic head, the levels, the option "Images with no right side up", the measure on the reference
labels and the card. The embeddings live in their own cache (the component is part of the extractor fingerprint).

- **Choosing it.** Models > Train, family step: "Perception Encoder memory", with four sizes: ViT-T/16 (6 M
  parameters, 25 MB), ViT-S/16 (24 M, 95 MB, the default), ViT-B/16 (93 M, 375 MB) and ViT-L/14 (316 M, 1,269 MB).
  The first learning with a size asks for the consent to download its weights and shows the size and the licence
  first. The API takes the family in the body of `POST .../learn` (`{"family": "cls-memory-pe"}`).
- **Input.** Each checkpoint has one input size (384 px for ViT-T and ViT-S, 224 for ViT-B, 336 for ViT-L), set by the
  variant; the image is squashed to it, mean and std 0.5.
- **Near-duplicate groups.** Like SigLIP 2, the vectors of a CLIP-style network sit close to each other, so the
  component file says `"near_duplicates": false` and the embed job leaves the groups of the project as they are.
- **Licence.** Apache-2.0, code and weights; no form and no login to download [Fact: model cards of the
  `timm/vit_pe_core_*.fb` repositories]. Source: https://github.com/facebookresearch/perception_models.
- **Why another CLIP-style backbone.** It brings a small-to-large ladder under one licence; which size and which
  backbone suit a dataset is measured, not assumed: learn once with each and compare the versions in Evaluate.

## The family `cls-memory-siglip2` (available)

The same learning from examples as `cls-memory-dinov2`, with the component `siglip2` as the backbone: the SigLIP 2
ViT-B/16 image tower, pooled by its attention head (see the backbone table above). Everything after the embedding
is shared: the job `learn_and_suggest`, the examples, the automatic head (prototype, ridge or k-NN), the levels
(*Likely*, *Uncertain*, *Don't know*) and their calibration, the option "Images with no right side up", the measure
on the reference labels and the card. Only the embeddings differ, and they live in their own cache (the component
is part of the extractor fingerprint), so learning with one family never reuses or replaces the vectors of the
other.

- **Choosing it.** Models > Train, family step: "SigLIP 2 memory", one size (ViT-B/16, 93 M parameters). The
  first learning asks for the consent to download the weights (372 MB, Apache-2.0) and shows the size and the
  licence first. The API takes the family in the body of `POST .../learn` (`{"family": "cls-memory-siglip2"}`);
  without it the learning is `cls-memory-dinov2`, as from Label and Data.
- **Cost.** A ViT-B on 224 x 224 inputs: on CPU it embeds several times slower than DINOv2 ViT-S/14 (the
  manifest says `slow` on CPU), once per image, because the vectors are cached; the head is as fast as for
  DINOv2.
- **Near-duplicate groups.** The groups that keep the measure honest (examples and measured images in different
  groups, bootstrap by group) stay those of the DINOv2 embeddings: SigLIP 2 vectors are so close to each other
  that the threshold chosen on DINOv2 (0.95) joins almost every image (on Magnetic Tile, 1,313 of 1,344 images in
  one group), so its component file says `"near_duplicates": false` and its embed job leaves the groups of the
  project as they are. A project that was never embedded with DINOv2 has no groups: each image is its own group.
- **Why a second backbone.** SigLIP 2 is trained to match images with text (sigmoid loss, WebLI), DINOv2 with
  self-supervision on images alone, so they see different things; which one suits a dataset is measured, not
  assumed: learn once with each and compare the two versions in Evaluate (same reference images, paired
  bootstrap).

**Measured on Magnetic Tile** (Magnetic Tile Defect: 1,344 images, 6 classes, very unbalanced; a labelled import
with 20 examples per class teaching, drawn by the import, and the other 1,224 images as reference labels; the
same examples and the same reference for both families; default options, so no rotation averaging; macro-F1 with
its 95% group-bootstrap interval over the 761 near-duplicate groups of the reference):

| Family | Backbone | Head chosen | Macro-F1 | Accuracy | n |
|---|---|---|---|---|---|
| `cls-memory-dinov2` | DINOv2 ViT-S/14 (CPU default) | ridge | 0.63 (0.57 to 0.68) | 0.76 (0.73 to 0.79) | 1,224 |
| `cls-memory-siglip2` | SigLIP 2 ViT-B/16 | ridge | 0.59 (0.53 to 0.65) | 0.76 (0.72 to 0.79) | 1,224 |

Compare (B = SigLIP 2, A = DINOv2): difference of macro-F1 -0.04 (-0.08 to +0.00), verdict **No clear
difference**. Both put about two thirds of the answers in *Likely*, right about 88% (DINOv2) and 89% (SigLIP 2)
of the time. On the same CPU, SigLIP 2 ViT-B/16 embedded about 4.5 times slower per image than DINOv2 ViT-S/14. On this
texture dataset SigLIP 2 brings no gain for a higher cost, so DINOv2 stays the recommended family; SigLIP 2 is
there to be measured on datasets of natural scenes and objects, where its image-text training may help more.

## The family `cls-memory-timm` (available)

The same learning from examples as `cls-memory-dinov2`, on a convolutional network trained to classify ImageNet,
through timm: ConvNeXt-T (component `convnext`) or EfficientNet-B0 (component `efficientnet`). Everything after
the embedding is shared with the other memory families (the job `learn_and_suggest`, the automatic head, the
levels and their calibration, "Images with no right side up", the measure and the card), and each network keeps
its own cache.

| Variant | Network | Weights | Licence | Default on |
|---|---|---|---|---|
| `convnext-t` | ConvNeXt-T (timm `convnext_tiny.fb_in22k_ft_in1k`), 28 M parameters, embedding of 768 | 114 MB, ImageNet-22k then ImageNet-1k, pinned commit and SHA-256 | Apache-2.0, code and weights [Fact: model card of `timm/convnext_tiny.fb_in22k_ft_in1k`] | CPU, CUDA, MPS |
| `efficientnet-b0` | EfficientNet-B0 (timm `efficientnet_b0.ra_in1k`), 5.3 M parameters, embedding of 1280 | 21 MB, ImageNet-1k, the file the fine-tuning family uses | Apache-2.0, code and weights [Fact: model card of `timm/efficientnet_b0.ra_in1k`] | |

- **Choosing it.** Models > Train, family step: "ConvNeXt or EfficientNet memory", then the size. The variant
  of the family names its backbone, so `POST .../learn` takes `{"family": "cls-memory-timm", "variant":
  "efficientnet-b0"}`; without a variant the backbone is ConvNeXt-T. The first learning with each network asks
  for the consent to download its weights, with the size and the licence.
- **Cost.** Both run on a CPU: EfficientNet-B0 is the lightest network of the memory families (about twice as
  fast per image as DINOv2 ViT-S/14), ConvNeXt-T the slowest of the three (about half the speed of DINOv2
  ViT-S/14), once per image, because the vectors are cached.
- **Near-duplicate groups.** Their embed job groups near-duplicates like the DINOv2 one, with the same cosine
  threshold (0.95): on Magnetic Tile ConvNeXt-T made 956 groups of the 1,344 images (the largest of 12), close
  to the 762 of DINOv2, so the groups stay meaningful.
- **Why a CNN.** ImageNet features see objects, colour and texture the way a supervised classifier does; on
  natural objects they can match self-supervised ones at a lower cost, and on textures and defects they are
  usually weaker. Which one suits a dataset is measured: learn with each and compare the versions in Evaluate.

**Measured on Magnetic Tile** (the setup of the SigLIP 2 comparison above: a labelled import with 20 examples per
class teaching, seed 0, and the other 1,224 images as reference labels; the same examples and reference for the
three versions; default options; macro-F1 with its 95% group-bootstrap interval):

| Family | Backbone | Head chosen | Macro-F1 | Accuracy | n |
|---|---|---|---|---|---|
| `cls-memory-timm` | ConvNeXt-T | ridge | 0.55 (0.49 to 0.60) | 0.65 (0.62 to 0.69) | 1,224 |
| `cls-memory-timm` | EfficientNet-B0 | ridge | 0.55 (0.47 to 0.61) | 0.67 (0.62 to 0.73) | 1,224 |
| `cls-memory-dinov2` | DINOv2 ViT-S/14 | ridge | 0.56 (0.49 to 0.61) | 0.70 (0.65 to 0.74) | 1,224 |

Compare against DINOv2 (paired bootstrap over 762 groups): ConvNeXt-T -0.01 (-0.05 to +0.04), EfficientNet-B0
-0.01 (-0.05 to +0.04), both **No clear difference**. *Likely* covered 56% (ConvNeXt-T), 60% (EfficientNet-B0)
and 73% (DINOv2) of the answers, right 80%, 82% and 81% of the time. On this texture dataset the ImageNet
networks bring no gain over DINOv2; EfficientNet-B0 gets there with the cheapest embedding.

## The family `cls-finetune-timm` (available)

Fine-tuning: a pretrained network gets a new linear head (one output per class) and its last blocks are trained
on the examples. It is slower than learning from examples and needs more of them, but it adapts the features
themselves, which pays off once every class has dozens of examples. The worker (`ml/workers/finetune.py`) runs in
the ML Python on the lane of its device; the server prepares the data and keeps the results (`ml/learning/finetune.py`).

| Variant | Network | Weights | Licence | Default on |
|---|---|---|---|---|
| `efficientnet-b0` | EfficientNet-B0 (timm `efficientnet_b0.ra_in1k`), 5.3 M parameters, global average pool | component `efficientnet`: 21 MB, ImageNet-1k, pinned commit and SHA-256 | Apache-2.0, code and weights [Fact: model card of `timm/efficientnet_b0.ra_in1k`] | CPU |
| `dinov2-s` | DINOv2 ViT-S/14 (timm `vit_small_patch14_dinov2.lvd142m`), class token | component `dinov2`, the same file the embeddings use | Apache-2.0 | CUDA, MPS |

**Data.** The examples are every label a person made, corrected or confirmed, never a reference label. Each
version trains on **all** of them (full replay): continual learning without forgetting, at the price of a
training that grows with the project. A class with fewer than 4 examples is left out of the training and listed
in the card. Training starts from the pretrained weights every time (no warm start from the previous version).

**Split.** Training and validation are stratified by class and by near-duplicate group: a group goes whole to
one side, every class with two groups or more sends about `validation_share` of its images to the validation,
and keeps at least one for training (`ml/core/split.py`). The split is drawn from `seed` and written in the card.

**Training.** AdamW (the head learns 10 times faster than the blocks), cosine schedule, label smoothing 0.1,
class-balanced sampling, augmentation (random crop, mirror, brightness and contrast; with `rotations`, also
rotations by 90 degrees and vertical mirrors, for images without orientation). After each epoch the macro-F1 and
the cross-entropy (`val_loss`) on the validation are measured and sent as an `epoch` line; the weights of the best
epoch are kept and the training stops after `patience` epochs without a better one. The best epoch has the highest
macro-F1 and, on a tie, the lower validation loss: the validation part is small, so its macro-F1 moves in large
steps and often reaches its ceiling at once, and the loss keeps telling the epochs apart. The early stop counts
from that same best epoch, and Runs marks it the same way. A cancel stops between two batches and makes no version.
Batch norms of frozen layers stay in evaluation mode.

**Levels.** *Likely* when the margin of the softmax (best minus second best) reaches a threshold calibrated on
the validation answers with the rule of the memory family (a lower confidence bound of the precision; no
*Likely* while the validation has fewer than 30 images); every other answer is *Uncertain*. A fine-tuned
network has no *Don't know* and no examples to show next to a suggestion.

**Parameters** (`GET /api/families?functionality=classification` gives the schema and, per device kind, the
defaults a job gets):

| Parameter | Default (GPU / CPU) | Meaning |
|---|---|---|
| `epochs` | 30 / 12 | the most epochs |
| `batch_size` | 32 / 16 | images per step |
| `learning_rate` | 0.0003 | of the trained blocks; the head uses 10 times more |
| `unfrozen_blocks` | 2 | the last blocks trained (0: the head only; as many as the network has: everything) |
| `image_size` | 224 | 448 only for tiny defects (about 4 times slower) |
| `augmentation` | `light` | `none`, `light` (crop 85 to 100%), `strong` (crop 60 to 100%, stronger jitter) |
| `rotations` | off | rotate and mirror the training images (textures, parts, cells) |
| `balanced_sampling` | on | each class drawn equally often |
| `patience` | 5 | early stopping on the validation macro-F1, ties broken by the validation loss (0: never) |
| `validation_share` | 0.2 | share of each class for the validation |
| `seed` | 0 | the split, the order and the augmentation |

**The version.** `models/m<N>/` gets `weights/model.pt`, the answers for every image nobody labelled
(`answers.json`) and the card: family, variant, component and its pinned weights, parameters, classes, support
and its fingerprint, split, history per epoch, best epoch, validation metrics, level threshold, the measure on
the reference labels with intervals (as for the memory family), timing and environment. The run log
(`GET .../runs`) follows the training epoch by epoch.

**Suggestions.** A training never writes suggestions: a person makes a version current
(`POST .../models/{n}/current`), which writes its answers at once; `POST .../predict` runs the current
fine-tuned version again, for images added since.

**Export.** `POST .../models/{n}/export` writes `model.onnx` (opset 17; input `image`, float32
`(N, 3, size, size)` normalised with the ImageNet mean and std after a squash resize; output `logits`) and
`model.json` (the classes in the order of the outputs with their names, the preprocessing, the result of the
check and the card) into a new or empty folder outside the workspace. The export needs the `onnx` package in the
ML Python (extra `onnx`); when ONNX Runtime is installed too, the file is run once and compared with PyTorch
(`check`: `passed` or `failed`), otherwise the check is `skipped` with the reason and the message after the job
says the file was not checked. A `failed` check delivers nothing: the job fails with `export_check_failed`.
`model.json` also carries the `sha256` and `bytes` of `model.onnx` and the `app_version` that wrote it.

## The family `cls-finetune-dinov2` (available)

The fine-tuning of `cls-finetune-timm` (same split, training, early stopping, levels, version, suggestions and
export: the section above) on a larger network, DINOv2 ViT-B/14 (timm `vit_base_patch14_dinov2.lvd142m`, 86 M
parameters; the weights of the component `dinov2`, 346 MB, Apache-2.0), for the moment the memory stops
improving.

| Method | What trains | Default |
|---|---|---|
| `lora` | every pretrained weight stays frozen; the `qkv` and `proj` layers of the attention of every block get a low-rank update (rank `lora_rank`: 4, 8 or 16; scaled by 16 / rank), plus the head and the final norm | yes |
| `last_blocks` | the last `unfrozen_blocks` blocks whole (0 to 12), plus the head and the final norm | |

- **LoRA without a new package.** The update is two small linear layers per attention layer, written in
  PyTorch in the worker; after the training it is folded into the layers, so `weights/model.pt` is a plain timm
  network and prediction and the ONNX export read it like any other fine-tuned version.
- **Defaults.** CPU: 8 epochs, batch of 8; GPU: 30 epochs, batch of 32; learning rate 0.0002 (the head 10 times
  more). A ViT-B is slow on a CPU; the family says `slow` there and is meant for a GPU.
- **When.** Models > Train shows the rule on the row of the family: recommended once every class has about 50
  examples and the last two memory versions showed "No clear difference" (the memory stopped improving), with
  the smallest class and the verdict of the last two memory versions while it does not hold (`advice` in the
  state of `GET .../models`; `ml/learning/advice.py`). The rule never trains anything by itself.

**Measured on Magnetic Tile, on a CPU** (the examples and reference of the memory measure above: 20 examples per
class, 95 for training and 25 for validation, 1,224 reference images; LoRA rank 8, the CPU defaults): the
validation macro-F1 rose from 0.03 after the first epoch to 0.54 at the seventh (the best), and the version
measured a macro-F1 of 0.56 (0.50 to 0.61) and an accuracy of 0.73 (0.68 to 0.77) on the reference. Compared
with `cls-memory-dinov2` ViT-S/14 on the same images: difference +0.00 (-0.04 to +0.04), **No clear
difference**. With 20 examples per class the rule above does not recommend it yet; this run checks that the
training, the measure, the card and the export work end to end on a CPU, not what the family gives with 50
examples per class on a GPU. With 25 validation images there is no *Likely* (it needs 30).

## Approaches

| Approach | When | Cost |
|---|---|---|
| `memory` (default) | from 1 label per class; the live loop | embeddings once per image; fast head refit |
| `finetune` | from about 50 to 100 images per class, when the memory stops improving (it runs from 4) | heavy: much lighter on a GPU; on a CPU the app offers it with a warning |

## Families

| Family id | Network | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `cls-memory-dinov2` | DINOv2 + automatic head (prototype, ridge, k-NN) | Apache-2.0 code and weights [Fact] | ViT-S/14 22 M, 88 MB; ViT-B/14 86 M, 346 MB (the backbone above); ViT-L/14 about 1.2 GB; `reg4` variants | good / good | 224, 448, 672 px (multiples of 14); optional 2x2 tiling + global | yes (backbone + head fused) | proven | available |
| `cls-memory-siglip2` | SigLIP 2 ViT-B/16 image tower (attention pooling) + automatic head (section above) | Apache-2.0 code and weights [Fact: model card of `timm/vit_base_patch16_siglip_224.v2_webli`] | ViT-B/16 93 M, 372 MB | slow / good | 224 px (fixed by the checkpoint) | yes (backbone + head fused) | practical | available |
| `cls-memory-bioclip2` | BioCLIP ViT-B/16 or BioCLIP 2 ViT-L/14 image tower (biological images only) + automatic head (section above) | MIT code and weights [Fact: model cards of `imageomics/bioclip` and `imageomics/bioclip-2`] | ViT-B/16 86 M, 599 MB; ViT-L/14 304 M, 1,711 MB (both towers) | slow / good | 224 px (fixed by the checkpoint) | yes (backbone + head fused) | experimental | available |
| `cls-memory-tips` | TIPS S/14 or TIPSv2 B/14, L/14 image tower (class token) + automatic head (section above) | Apache-2.0 code and weights [Fact: github.com/google-deepmind/tips] | S/14 22 M, 88 MB; B/14 86 M, 345 MB; L/14 303 M, 1,216 MB (vision only) | slow / good | 448 px (224 on request) | yes (backbone + head fused) | experimental | available |
| `cls-memory-pe` | Perception Encoder Core image tower (attention pooling) + automatic head (section above) | Apache-2.0 code and weights [Fact: model cards of `timm/vit_pe_core_*.fb`] | ViT-T/16 6 M, 25 MB; ViT-S/16 24 M, 95 MB; ViT-B/16 93 M, 375 MB; ViT-L/14 316 M, 1,269 MB | slow / good | 384 (T, S), 224 (B), 336 (L) px, fixed by the checkpoint | yes (backbone + head fused) | practical | available |
| `cls-memory-timm` | ConvNeXt-T or EfficientNet-B0 (timm, ImageNet weights) + automatic head (section above) | Apache-2.0 code and weights [Fact: model cards of `timm/convnext_tiny.fb_in22k_ft_in1k` and `timm/efficientnet_b0.ra_in1k`] | ConvNeXt-T 28 M, 114 MB; EfficientNet-B0 5.3 M, 21 MB | good / good | ConvNeXt-T 224, 288, 384 px; EfficientNet-B0 224, 448 px | yes (backbone + head fused) | practical | available |
| `cls-finetune-timm` | EfficientNet-B0 or DINOv2 ViT-S/14, last blocks + linear head fine-tuned (section above) | Apache-2.0 code and weights [Fact] | EfficientNet-B0 5.3 M, 21 MB; ViT-S/14 22 M, 88 MB | slow / good | 224, 448 | yes (`model.onnx` + `model.json`) | practical | available |
| `cls-finetune-dinov2` | DINOv2 ViT-B/14, LoRA or last blocks + linear head (section above) | Apache-2.0 code and weights [Fact] | ViT-B/14 86 M, 346 MB | slow / good | 224, 448 | yes (`model.onnx` + `model.json`) | practical | available |

In the picker the networks are shown under families (`group` in the manifest): **DINO** (`cls-memory-dinov2`,
`cls-memory-dinov3`, `cls-finetune-dinov2`), **CLIP-like**, pretrained on images and text (`cls-memory-siglip2`, `cls-memory-pe`),
**Distilled**, **Efficient CNNs** (`cls-memory-timm`, `cls-finetune-timm`) and **Domain** (networks trained for one kind
of image), in that order, once the type offers 6 or more networks in 2 or more families of 2 or more; below that they
are one list. How a network learns (from examples or by fine-tuning) is a chip and a filter, not a family. The
recommended network is `recommended_for` in its manifest (`cls-memory-dinov2` on every device, the table below).

The automatic head (all `memory` families): ridge, and the best of prototype, ridge and k-NN by leave-one-out when
every class has at least 10 examples (see the family above). It runs in the core (NumPy), so a memory family only needs a worker for `embed`. Novelty ("Don't know") is the k-NN
distance to the support in the same embedding space.

### Networks not included

**Coverage.** The app uses eight backbones for classification: DINOv2, DINOv3, SigLIP 2, Perception Encoder, BioCLIP 2, TIPS, ConvNeXt and EfficientNet, in memory and fine-tuned heads. Candidates left out are gated pathology models, domain models, backbones that duplicate one of these, or head methods that are not networks.

A network is left out when its weights need an account, form or payment, or when it duplicates a family above or only
varies one without adding a function; research-only licences alone are not a reason.

| Network | Source | Reason |
|---|---|---|
| UNI, UNI2-h, Virchow2, H-optimus-0 and -1, Hibou (B, L), Prov-GigaPath | [MahmoodLab/UNI](https://huggingface.co/MahmoodLab/UNI), [paige-ai/Virchow2](https://huggingface.co/paige-ai/Virchow2), [bioptimus/H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0), [histai/hibou-L](https://huggingface.co/histai/hibou-L), [prov-gigapath](https://huggingface.co/prov-gigapath/prov-gigapath) | Pathology foundation models, all gated on Hugging Face: they need an account and an access form (`gated: auto`; H-optimus-1 `manual`) [Fact]. No timm copy was found [Fact] |
| `facebook/dinov3-*` official repos | [facebook/dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) | Manual gate (`gated: manual`) [Fact]; the app uses the ungated timm copies instead (`gated: false`, licence `dinov3-license`, custom), see  [Fact] |
| Franca | [valeoai/Franca](https://github.com/valeoai/Franca) (Apache-2.0 [Fact]) | DINOv2-class ViT trained on open data; same role as `cls-memory-dinov2` and `cls-memory-dinov3`, no gain shown on few-shot classification [Verify] |
| Web-SSL DINO | [facebook/webssl-dino300m-full2b-224](https://huggingface.co/facebook/webssl-dino300m-full2b-224) (ungated, cc-by-nc-4.0 [Fact]) | Same self-supervised memory role as DINOv2 and DINOv3; the gain reported is on language-model tasks, not on classification [Verify] |
| I-JEPA | [facebook/ijepa_vith14_1k](https://huggingface.co/facebook/ijepa_vith14_1k) (ungated, cc-by-nc-4.0 [Fact]) | Features are weaker than DINOv2 for k-NN and linear probes, which is what a memory family uses [Verify] |
| ConvNeXt V2 | [facebook/convnextv2-base-22k-224](https://huggingface.co/facebook/convnextv2-base-22k-224) (ungated, apache-2.0 [Fact]) | Same convolutional role as `cls-memory-timm` (ConvNeXt, EfficientNet); little gain expected [Verify] |
| MAE | [facebook/vit-mae-base](https://huggingface.co/facebook/vit-mae-base) (ungated, apache-2.0 [Fact]) | Features need fine-tuning to be useful and are poor for a memory head; `cls-finetune-timm` covers fine-tuning [Verify] |
| MetaCLIP | [facebook/metaclip-b16-fullcc2.5b](https://huggingface.co/facebook/metaclip-b16-fullcc2.5b) (ungated, cc-by-nc-4.0 [Fact]) | CLIP family; same image-tower role as `cls-memory-siglip2` [Verify]; cc-by-nc-4.0 is allowed here, so the reason is the overlap |
| EVA-02 CLIP | [timm/eva02_base_patch16_clip_224.merged2b](https://huggingface.co/timm/eva02_base_patch16_clip_224.merged2b) (ungated, MIT [Fact]) | CLIP family; overlaps `cls-memory-siglip2` at a larger size [Verify] |
| MobileNetV4, EfficientViT, RepViT | timm | Variants of `cls-memory-timm`, not separate families; they join as variants there [Estimate] |
| FastViT | timm | The image tower of MobileCLIP2, which overlaps the general backbones above [Estimate] |
| RanPAC, Tip-Adapter, SimpleShot | papers and code | Head methods on top of an embedding, not networks [Fact] |
| MobileCLIP2 | [apple/ml-mobileclip](https://github.com/apple/ml-mobileclip) | MIT code; the models are under the Apple ML Research Model Terms of Use (research use, recorded if added; not the reason) [Fact, README]. A light CLIP-style image tower, but the CLIP role is already covered by `cls-memory-siglip2`, `cls-memory-pe` and `cls-memory-bioclip2`, and the light role by DINOv3 ViT-S/16 and `cls-memory-timm`; it adds no result the app lacks [Estimate] |
| AIMv2 | [apple/ml-aim](https://github.com/apple/ml-aim), [apple/aimv2-large-patch14-224](https://huggingface.co/apple/aimv2-large-patch14-224) | The Hugging Face card lists the licence `apple-amlr` (not the reason for leaving it out) [Fact]. The smallest published size is about 0.3 B parameters, heavy for a CPU, and it overlaps DINOv2, DINOv3 and Perception Encoder, which are lighter [Estimate] |
| C-RADIO | [NVlabs/RADIO](https://github.com/NVlabs/RADIO) | C-RADIO weights are under the NVIDIA Open Model License; the repository code is under the NVIDIA Source Code License-NC, and RADIO and E-RADIO weights under a non-commercial licence [Fact, README]; the licence is not the reason. A multi-teacher backbone (DINOv2, SigLIP and SAM distilled into one) whose smallest size is a ViT-B, heavier than the ViT-S the app runs on a CPU, and whose features overlap the backbones above [Estimate] |
| RAD-DINO | [microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino) | MIT; the card says it is shared for research only and not for clinical practice [Fact]. Medical-only (chest X-ray): left out on purpose, the app targets general visual concepts |
| Phikon-v2 | [owkin/phikon-v2](https://huggingface.co/owkin/phikon-v2) | Owkin non-commercial licence, linked as LICENSE.pdf on the card [Fact]. Medical-only (histology): left out on purpose, the app targets general visual concepts |

## Parameters

| Parameter | Families | Default | Notes |
|---|---|---|---|
| `variant` | all | GPU ViT-B/14, CPU ViT-S/14 | |
| `resolution` | all | 224 | 448 or tiling for small defects that a resize erases; changes `extractor_fp` |
| `tiling` | memory | off | 5 views, max-pooling of per-tile scores; 5x the embedding cost |
| `head` | memory | `auto` | `prototype`, `ridge`, `knn` |
| `no_orientation` | memory | off | on for images without an "up" (textures, parts): embeddings averaged over rotations |
| `symmetries` | memory | 4 | 4 rotations, or 8 with the mirror images; only with `no_orientation`; changes `extractor_fp` |
| `epochs`, `learning_rate`, `unfrozen_blocks`, `batch_size`... | finetune | see the family above | CPU defaults are smaller |

## Recommended family

| Device | Rule |
|---|---|
| GPU | `cls-memory-dinov2` ViT-B/14 at 224 px; recommend `cls-finetune-dinov2` (ViT-B, LoRA) once every class has about 50 support images and the last two memory versions showed "No clear difference" (shown on the row of the family in Models > Train) |
| CPU | `cls-memory-dinov2` ViT-S/14 at 224 px (`cls-memory-siglip2` measured no better on Magnetic Tile, several times slower); fine-tuning (`cls-finetune-timm`, EfficientNet-B0 by default) offered as slow, with a warning |

## Continual learning

Memory: each new label adds a row; a new class adds a column; the head is recomputed from scratch. Fine-tune:
on request, full replay of the support, from the pretrained weights each time; a class can be added at any time. Only the current version, chosen
by a person, writes suggestions; two versions are compared on the same reference images
([evaluation.md](evaluation.md#24-comparing-two-versions)).

### Learning again on its own

An optional setting per project and type (`models/auto_learn.json`, off by default): after `every` new examples
(5 to 1000, 20 by default: it keeps the light learning close to learning at every label, a mean macro-F1 gap of about 0.01 in an offline replay on a real project, with half the versions of 10) the app learns again and makes a new version, with the family, variant, views and
head of the newest version. The server decides after each label of a person is written. It starts only when
all of these hold: the setting is on; no learning or embedding of the project is waiting or running; no
version was made current (a pinned version keeps the suggestions, so a new version would change nothing); the
type has a first version and at least 30 examples (below that nothing is Likely); the last learning on its own
did not fail, or `every` more examples came since; every image has an embedding and the weights are on this
computer; `every` examples came since the newest version; the last learning on its own ended over 60 seconds ago.
It never queues an embedding, never downloads weights, waits in the light lane behind what runs and never
touches a label. The run says `origin: auto`; every version made on its own is measured on the reference as always,
and none is made current by the app. A failure is shown and tried again after `every` more examples. The state
(`off`, `counting`, `below_min`, `no_version`, `queued`, `running`, `pinned`, `not_embedded`, `no_weights`,
`error`) is in `state.auto` of `GET .../models`.

The default comes from an offline replay on the weather project (cached embeddings, `heads.fit`, labels in
random order from 30 to 400, 5 seeds, a fixed group-aware test split, mean macro-F1 gap to learning at every
label): N=5 gap 0.0019 with 75 versions, N=10 0.0045 with 38, N=20 0.0109 with 19, N=50 0.0277 with 8. The
largest N with a gap of at most 0.01 is 10.

### Most useful first (which image to label next)

`ml/embeddings/ranking.py` orders the images nobody labelled so that each label teaches more (active learning), from the
cached embeddings and the suggestions of a version; it never sees the images kept to measure, so their presence
changes nothing in the order. Before the first version it is a farthest-first traversal (k-center greedy): the
image nearest to the mean first, then each time the image farthest in cosine from the examples and from the
images picked before. With a version, the images are ranked Don't know first, then by margin ascending (the
model hesitates between two classes), and the order is built in blocks of 10: the first 8 images of a block are
picked farthest-first among the next 30 of that ranking, with at most one image per near-duplicate group, so a
block never spends its labels on near-copies or on one confusable pair, and the last 2 are drawn at random (see
below). After 500 images the ranking alone decides. Each image carries a reason in words: *Unsure* (low margin),
*Looks new* (Don't know) or *Adds variety* (picked for coverage, or drawn at random).

**Strategy by round.** A round is one learning (the number of the version). In the first two rounds the order
*explores* (the 8 picked among the next 30, as above); from the third round it *refines*: the 8 are picked among
the next 10 images of the uncertainty ranking, and spread only chooses and orders them, because by then the
classes are covered and a label is worth more where the model hesitates. The switch is a pure function of the
round (`strategy_of`), checked with a golden order in the tests.

**Drawn at random.** The threshold of *Likely* is learnt by leave-one-out on the examples
([Levels](#the-family-cls-memory-dinov2-available)). An order that only picks hard images makes those examples
hard ones: their leave-one-out answers are wrong too often even at large margins, so the threshold rises above
every answer and nothing is Likely any more, while the images still to label are mostly easy. So the last 2
images of every block are drawn at random among the images nobody labelled, whatever their suggestion: the
labels of a person who follows the order keep a sample of every kind of image, and the calibration stays
reachable. The draw is a SHA-256 of the image id (`ranking.draws_of`), so the order is the same every time and
does not depend on the order of the files; the images kept to measure are never drawn. The calibration itself
does not change. The cold start (no version yet) draws nothing. Measured below.

**Round indicator.** Under each version in Models, one line gives how many of the suggestions of that round a
person answered one by one were accepted without edit (`GET .../review/rounds`, from the origin kept on each
label). Corrected labels count as edits; a batch accept and a rejection are not counted. They are counts, not
a measure of the model, and they decide nothing.

**Measured.** An offline replay (`tools/eval/classification/order.py`, not shipped) on the cached DINOv2 ViT-S/14 embeddings with
the app's `heads.fit` (`auto`): 5 seeds, a random group-aware reference of 30% of the near-duplicate groups that
is never picked from; each order starts with no label, labels 10 images per round (the true class answers) and
learns again after every round, up to 20 labels per class. Orders: random, margin, entropy (softmax of the scores
at T = 0.1), k-center, and the mix above. The target is the macro-F1 random reaches at 100 labels (half the
budget on smaller datasets); the saving is against the labels random needs to reach it. Datasets: weather (11
classes, 1,621 images), Magnetic Tile (6 classes, 1,344 images, 952 of them defect-free) and a subset of
Imagenette (10 classes, 120 images, so its target is at 40 labels and it is noisy).

| Dataset | Target (labels: macro-F1) | random | margin | entropy | k-center | mix (shipped) | mix, worst round vs random |
|---|---|---|---|---|---|---|---|
| Weather | 100: 0.786 | 100 | 68 (32%) | 88 (12%) | 168 (-68%) | 80 (20%) | +0.008 |
| Magnetic Tile | 60: 0.278 | 60 | 38 (36%) | 29 (51%) | 14 (77%) | 20 (67%) | +0.073 |
| Imagenette (subset) | 40: 0.868 | 40 | 26 (34%) | 26 (35%) | 20 (50%) | 19 (52%) | -0.005 |

The rule fixed before running: the order ships when it needs at least 15% fewer labels than random on 2 of 3
datasets; the mix does on all three. k-center alone is the best on the unbalanced texture dataset but worse than
random on the balanced natural images (it labels outliers), and margin alone is weaker where classes are rare;
the mix is never far from the best. Entropy needs probabilities the scores are not (one more tuned number) and is
not better than margin overall (worse on weather, alike on Imagenette, better on Magnetic Tile), so the margin
already in every suggestion is used. That table was measured before the strategy by round and the images drawn
at random: every block was picked among the next 30 and nothing was drawn.

**Calibration.** Labelling the hard images first biases the examples, and the threshold of *Likely*, learnt by
leave-one-out on them, can become unreachable: with the order of the table above, weather ended with no Likely
answer (random: 0.929 precision over 1,833 Likely answers), while where Likely existed its precision stayed at or
above 0.9 (Magnetic Tile 0.968, Imagenette 0.983). Oxford-IIIT Pet (37 classes, 7,349 images) showed it again and
on two backbones, so the order now draws 2 images of each block at random (above). The same replay, with the
tool's `mix` now calling the order as the learning does (strategy by round, draws by image id): 2 seeds, target
the macro-F1 random reaches at 100 labels (DINOv2 ViT-B/14: 0.629; SigLIP 2 ViT-B/16: 0.489), Likely measured on
the reference at the end of the budget (740 labels) as the app measures it (about 2,200 reference images per
seed):

| Backbone | Order | Labels to reach the target (saving) | Worst round vs random | Likely at the end: precision (answers), seed 0; seed 1 |
|---|---|---|---|---|
| DINOv2 ViT-B/14 | random | 100 | +0.000 | 0.941 (2,163); 0.949 (2,158) |
| DINOv2 ViT-B/14 | mix of the first table (next 30, nothing drawn) | 48 (52%) | -0.007 | none; none |
| DINOv2 ViT-B/14 | mix before (strategy by round, nothing drawn) | 54 (46%) | +0.001 | none; 0.998 (1,515) |
| DINOv2 ViT-B/14 | mix, 1 drawn per block | 38 (62%) | -0.000 | 0.996 (1,653); 0.995 (1,708) |
| DINOv2 ViT-B/14 | **mix now, 2 drawn per block** | 43 (57%) | +0.013 | 0.984 (1,962); 0.993 (1,844) |
| SigLIP 2 ViT-B/16 | random | 100 | +0.000 | 0.929 (2,089); 0.912 (2,242) |
| SigLIP 2 ViT-B/16 | mix of the first table (next 30, nothing drawn) | 72 (28%) | +0.011 | none; none |
| SigLIP 2 ViT-B/16 | mix before (strategy by round, nothing drawn) | 67 (33%) | +0.011 | 0.993 (1,566); 0.992 (1,683) |
| SigLIP 2 ViT-B/16 | mix, 1 drawn per block | 69 (31%) | +0.016 | 0.993 (1,534); 0.991 (1,736) |
| SigLIP 2 ViT-B/16 | **mix now, 2 drawn per block** | 71 (29%) | +0.016 | 0.991 (1,727); 0.991 (1,724) |

With the examples the mix of the first table picked, at 740 labels on DINOv2 (seed 0), the leave-one-out accuracy
of the examples was 0.646 and 90% of their leave-one-out margins were at most 0.241, while the reference was
answered right 0.957 of the time with a median margin of 0.301: the examples are hard ones, wrong even at large
margins, not a shifted copy of the images to label. The rule fixed before the second backbone: 2 per block
stays when, on SigLIP 2, Likely exists on both seeds at the end with a precision of at least 0.9 and the saving
is within 10 points of the order before; it holds (29% against 33%). With 2 drawn per block Likely exists on every seed of
both backbones, its precision stays above 0.98, and at no round with 30 Likely answers or more did it fall below
0.955 (the same replay with the draws taken from a seeded generator); with this order a person still sees fewer
Likely answers than with a random order (1,724 to 1,962 of about 2,200), the levels stay cautious. Three other
ways were measured in the same replay and not adopted:

- **Weighting the leave-one-out answers** so they stand for the images still to label (by margin, in 5 or 10 bins
  of equal share of those images, or by how many of them each example is the nearest to), with the mix of the
  first table: no Likely on any seed of SigLIP 2 and, on DINOv2, only the nearest-example weights on one seed
  (0.991 over 1,936). The hard examples are wrong too often at every margin; weights cannot add right answers.
- **Calibrating on the images drawn at random only**: more Likely answers (DINOv2 0.957 over 4,371, SigLIP 2
  0.964 over 4,122, with 2 drawn per block), but the app would have to know which labels were drawn. Doing it
  with a fixed fifth of the images (by a hash of the id) that only the draws pick from cost labels on SigLIP 2
  (74, 26%) and its precision fell to 0.893 at one round, below the target.
- **Drawing 1 image per block**: on DINOv2 it saved more (62%), but 2 leaves twice as many random examples
  behind the threshold for the same cost within the noise of 2 seeds (SigLIP 2: 31% against 29%).

The weather, Magnetic Tile and Imagenette replays of the first table were not run again with the draws.

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).

## Measured through the application (#1084)

Oxford-IIIT Pet, 37 classes, 7,349 images: 370 labelled to learn (10 per class) and 6,979 kept as reference to measure, labels the models never learn from. Each family ran with its default parameters; the measure is the one the version card shows (macro-F1 with its 95 % bootstrap interval, n = 6,979).

| Family | Variant | macro-F1 (95 % interval) |
|---|---|---|
| `cls-memory-dinov2` | ViT-B/14 | 0.931 (0.925-0.937) |
| `cls-memory-timm` | ConvNeXt-T | 0.910 (0.903-0.916) |
| `cls-memory-siglip2` | ViT-B/16 | 0.915 (0.908-0.921) |
| `cls-memory-tips` | TIPSv2 L/14 | 0.918 (0.912-0.924) |
| `cls-memory-dinov3` | ViT-S/16 | 0.886 (0.878-0.893) |
| `cls-memory-pe` | ViT-S/16 384 | 0.839 (0.831-0.848) |
| `cls-memory-bioclip2` | BioCLIP 2 ViT-L/14 | 0.832 (0.824-0.841) |
| `cls-finetune-dinov2` | ViT-B/14 | 0.901 (0.894-0.907) |
| `cls-finetune-timm` | DINOv2 ViT-S/14 | 0.812 (0.803-0.820) |

Results and problems met: https://github.com/karemdm/continuous-learning/issues/1102. DINOv2 ViT-B/14 with memory is the best and stays the default; the DINOv2 fine-tune does not beat it with 10 examples per class (0.901 against 0.931, intervals apart). `cls-finetune-timm` stopped early at epoch 21 (best 16), with a validation macro-F1 of 0.812 on 74 images.
