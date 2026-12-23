# Research findings

What the literature and public benchmarks say about learning abstract visual concepts from a few dozen images,
and what that means for Continuous Learning. This is the evidence base behind [ARCHITECTURE.md](ARCHITECTURE.md)
and [models/](models/README.md).

**Tags**
- **[Fact]**: read at the source (paper table, official page, repository), with a link.
- **[Estimate]**: reasoning or arithmetic, not measured. Replaced by measurements from the `continuous-learning bench` command.
- **[Verify]**: secondary source, inaccessible page, or version-dependent. Check before relying on it.

Benchmark numbers come from the authors' own papers. They do not predict performance on your data: always
measure on a held-out check set. Licence notes are technical summaries, not legal advice.

---

## 1. Short answer

- It works, but not as a single model. The proven recipe has four parts:
  1. a **frozen foundation backbone** (DINOv2) that turns each image into an embedding, computed once and cached;
  2. a **light head or memory** (prototypes, ridge regression, k-NN) that refits fast enough to update on every label;
  3. **visual examples, not text**, as the prompt for detection and segmentation (text fails on concepts with no
     common name);
  4. **periodic fine-tuning with full replay** plus **active learning**, once there are dozens of labels.
- A few dozen images are enough to **pre-annotate**, not to ship a final model. Outside the COCO domain, few-shot
  numbers drop sharply.
- "Continual learning" in practice = **the memory grows and the head is refitted**. Because every labelled image
  is kept, there is nothing to forget. The real risks are regression and confusion between similar classes,
  controlled with a frozen check set and a verdict that never promotes itself.

### Per functionality, with tens of images

| Functionality | Verdict | GPU | CPU |
|---|---|---|---|
| Classification of texture or pattern (whole image) | **Realistic** | ViT-B/14, once per image | ViT-S/14, once per image |
| Anomaly / defects from normal images only | **Realistic** on MVTec-like data, hard on MVTec AD 2-like data | Larger backbones help on complex scenes | 448 px, once per image |
| Semantic regions (stains, corrosion, opacities) | **Useful as coarse pre-annotation** | Higher resolution, tiling | 448 px, patch-level masks |
| Detection / instances by example | **Weak outside the domain** | Batch job, best on GPU | Possible only as a slow batch job |
| Fine-tuning | Worth it once there are dozens of labels | Offered, with replay | Offered only with a warning (slow) |
| Click-to-segment | **Realistic** with the image encoder cached | Interactive | Interactive after a first-time encoder pass |

---

## 2. Hardware: what runs where

Policy: **GPU first (CUDA, MPS where available), CPU also supported**. Device `auto` = cuda > mps > cpu, chosen
per job and recorded in the job and the model card. Defaults scale with the device:

| Component | GPU default | CPU default |
|---|---|---|
| Backbone | DINOv2 ViT-B/14 | DINOv2 ViT-S/14 |
| Interactive segmentation | SAM 2.1 small | SAM 2.1 tiny |
| Fine-tuning | Offered | Offered with a warning |
| Resolution | 224 (global), 448 (patches) | same |

### 2.1 Relative CPU cost of the backbones

Cost relative to DINOv3 ViT-S/16 on a 16x16 patch grid, multi-threaded (= 1). The ratios are computed here from the
published latencies [Fact, CanViT Tab. 16, [link](https://arxiv.org/html/2603.22570v3); ratios = Estimate].

| Model | 8x8 grid | 16x16 | 32x32 | 64x64 |
|---|---|---|---|---|
| DINOv3 ViT-S/16, multi-threaded | 0.5 | 1 | 11 | 40 |
| DINOv3 ViT-S/16, one thread | 1.7 | 5.7 | 33 | 240 |
| DINOv3 ViT-B/16, multi-threaded | 1.4 | 5 | 27 | 100 |

- The cost grows much faster than the number of patches: going from a 16x16 to a 64x64 grid costs about 40 times
  more.
- ViT-B costs roughly 2.5 to 5 times what ViT-S costs on the same grid.
- DINOv2 ViT-S/14 at 224 px gives a 16x16 patch grid, the same attention cost as the DINOv3 S/16 column, so the
  table is a proxy for both [Estimate].
- AnomalyDINO-S (448 px) is one ViT-S forward pass per image, so its cost follows the ViT-S row
  [Fact, [2405.14529 Fig. 3](https://arxiv.org/html/2405.14529)].
- MobileSAM: its image encoder is about 50 times lighter than the SAM encoder, and the decoder costs the same for
  both [Fact, [README](https://github.com/ChaoningZhang/MobileSAM)]. The demo pipeline figure is weak: encoder and
  decoder are not separated.
- SAM 3 (community OpenVINO export, 1008 px): slow per image on a CPU [Verify].

### 2.2 CPU cost classes [Estimate]

Relative to one ViT-S/14 global embedding at 224 px (= 1).

| Operation | Cost class | Relative to the ViT-S/14 global |
|---|---|---|
| Head fit (prototype / ridge) | negligible | far below 1 |
| SAM decoder per click | light | below 1 |
| ViT-S/14 global, 224 px | light | 1 |
| ViT-B/14, 224 px | medium | about 4 |
| ViT-S/14, 2x2 tiles + global (5 views) | medium | about 5 |
| ViT-S/14 patches, 448 px | heavy | about 10 |
| SAM tiny encoder, 1024 px | heavy | about 3 to 15 [Verify] |

GPU rows are not tabulated: published GPU numbers are for larger models and other cards. The
`continuous-learning bench` command measures images per second and peak RAM of a backbone on the user's own
machine, and replaces every estimate here.

Design consequences: one heavy job per device at a time; embeddings cached once per image; learning runs only on
the cache; SAM encoder embeddings computed on demand.

### 2.3 Accelerators and runtimes

| Item | Licence | Support | Source |
|---|---|---|---|
| PyTorch CUDA / MPS / CPU | BSD | Primary path | [Fact] |
| ONNX Runtime | MIT [Verify: LICENSE not opened] | CPU EP by default; export target | [Fact, docs](https://onnxruntime.ai/docs/) |
| OpenVINO | Apache-2.0 | CPU and Intel integrated or discrete GPU; Windows iGPU needs the Intel driver [Verify per release] | [Fact, repo](https://github.com/openvinotoolkit/openvino) |
| ORT OpenVINO EP | n/a | Built-in EP is deprecated; use the separate Plugin EP with matched versions | [Fact, docs](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html) |
| ORT DirectML EP | n/a | Sustained engineering only | [Fact](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) |
| Anomalib to OpenVINO | Apache-2.0 | IR export; inferencer accepts CPU/GPU/NPU/AUTO | [Fact](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/deploy/index.html) |

OpenVINO usually speeds up CNNs on the CPU, less for some transformers; no DINOv2 measurement found
[Fact partial, [2607.11356](https://arxiv.org/pdf/2607.11356); ViT gain = Estimate]. It stays an optional
accelerator (planned). faiss, NNCF and Intel iGPU paths are out of scope: exact NumPy search over 30,000 x 384
vectors is already fast enough.

---

## 3. Backbones

| Backbone | Params | Licence | Published quality | Role |
|---|---|---|---|---|
| **DINOv2 ViT-S/14** (`vit_small_patch14_dinov2.lvd142m`; `reg4` variant has cleaner patch maps) | 21 to 22 M | **Apache-2.0**, code and weights, no gate | ImageNet k-NN 79.0, linear 81.1 [Fact, [README](https://github.com/facebookresearch/dinov2)] | CPU default |
| **DINOv2 ViT-B/14** | 86 M | Apache-2.0 | k-NN 82.1, linear 84.5 [Fact] | GPU default |
| DINOv3 ViT-S/16, S+/16 | 21 M, 29 M | **DINOv3 License** (Meta; gated; bars ITAR and military use; indemnity clause) | IN-ReaL 87.0 / 88.0; ADE20k 47.0 / 48.8 [Fact, [model card](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md)] | Later, behind a licence gate |
| DINOv3 ConvNeXt-T (distilled) | 29 M | DINOv3 License | IN-ReaL 86.6; ADE20k 42.7 [Fact] | Optional |
| SigLIP 2 B/16 | about 86 M vision | Apache-2.0 | Strong global semantics with text | Not a base: its value is text, and dense features are weaker than DINO for textures [Estimate] |
| MobileNet / ResNet18 | 3 to 12 M | BSD / Apache | Weak on texture and near-duplicates | Offline fallback only |

- The DINOv3 and DINOv2 cards use different benchmarks (IN-ReaL vs IN-val); a fair comparison is part of the
  evaluation protocol (section 9) [Verify].
- Keep input sizes to a small set of multiples of 14 (224, 448, 672). Positional-embedding interpolation matters
  for ONNX export [Estimate].
- Do not use the XRay-DINO or Cell-DINO weights: they are medical and microscopy domain models, left out on purpose (their licence, FAIR Noncommercial, is not the reason) [Fact, README].
- Size of an embedding: ViT-S global = 384 floats = 1.5 KB in fp32 (0.77 KB in fp16); ViT-B = 3 KB. Patch grids
  are what weigh on disk: ViT-S at 448 px = 32x32x384 = 0.77 MB per image in fp16 [Estimate: arithmetic].

### 3.1 Networks: purpose, what was implemented, what was rejected

One row per network. "Implemented" gives the family ids (`src/continuous_learning/ml/families/`) and, where it
helps, the component (`src/continuous_learning/ml/components/`). Where section 3 or 8 says "later" or "planned",
this table says what exists now. A rejection is listed only when its reason is written in the repository.

#### Implemented

| Network | Purpose (role) | Status | Where it is discussed |
|---|---|---|---|
| DINOv2 (ViT-S/14, ViT-B/14) | Frozen backbone: global embeddings for classification, patches for regions, anomaly and matching | Implemented: `cls-memory-dinov2`, `cls-finetune-dinov2`, `cls-finetune-timm`, `sem-memory-dense`, `sem-matching-patchknn`, `ano-anomalydino`, `ano-musc`, `det-matching-ntt`, `ins-matching-ntt` | Sections 3 and 4; [classification.md](models/classification.md) |
| DINOv2 with registers | Cleaner patch maps for a reconstruction decoder | Implemented: `ano-dinomaly` | [anomaly.md](models/anomaly.md) |
| DINOv3 (ViT-S/16, ViT-L/16) | Frozen backbone, memory classification and regions by prototypes or density ratio | Implemented: `cls-memory-dinov3`, `sem-matching-insid3`, `sem-matching-frost`; the ungated timm copies are used, licence custom | Section 8; [classification.md](models/classification.md), [segmentation.md](models/segmentation.md) |
| SigLIP 2 (ViT-B/16) | Second backbone for memory classification, trained with text | Implemented: `cls-memory-siglip2` | [classification.md](models/classification.md) |
| Perception Encoder Core | Backbone for memory classification | Implemented: `cls-memory-pe` | [classification.md](models/classification.md) |
| BioCLIP / BioCLIP 2 | Backbone for biological images only | Implemented: `cls-memory-bioclip2` (experimental) | [classification.md](models/classification.md) |
| TIPS | Backbone for memory classification | Implemented: `cls-memory-tips` (experimental) | [classification.md](models/classification.md) |
| ConvNeXt-T, EfficientNet-B0 (timm) | Convolutional backbones for memory classification; EfficientNet-B0 also for fine-tuning | Implemented: `cls-memory-timm`, `cls-finetune-timm` | [classification.md](models/classification.md) |
| OpenCLIP (ViT-B/16) | CLIP windows compared with sentences, for anomaly | Implemented: `ano-winclip` (experimental) | [anomaly.md](models/anomaly.md) |
| PatchCore (WideResNet-50-2) | Anomaly: coreset bank of normal patches | Implemented: `ano-patchcore` | Section 4.2; [anomaly.md](models/anomaly.md) |
| PaDiM (ResNet, WideResNet) | Anomaly: a Gaussian per position of CNN features | Implemented: `ano-padim` | [anomaly.md](models/anomaly.md) |
| EfficientAD | Anomaly: student trained against a frozen teacher | Implemented: `ano-efficientad` | [anomaly.md](models/anomaly.md) |
| WinCLIP | Anomaly with no or few Normal images | Implemented: `ano-winclip` (experimental) | [anomaly.md](models/anomaly.md) |
| Dinomaly | Anomaly: a decoder that rebuilds DINOv2 tokens | Implemented: `ano-dinomaly` (experimental) | [anomaly.md](models/anomaly.md) |
| MuSc | Anomaly with no label, each image against the others | Implemented: `ano-musc` (experimental) | [anomaly.md](models/anomaly.md) |
| Global embedding (DINOv3 class token, nearest Normal) | Anomaly of position and layout, where no patch is abnormal | Implemented: `ano-embedding` (experimental) | [anomaly.md](models/anomaly.md) |
| AnomalyDINO | Anomaly: k-NN of DINOv2 patches against normal images | Implemented: `ano-anomalydino` | Section 4.2 |
| SAM 2.1 | Click-to-segment; automatic masks for matching and for objects from boxes | Implemented: `int-sam21`, `det-matching-ntt`, `ins-matching-ntt`, `ins-derived-boxsam` | Section 4.5; [interactive.md](models/interactive.md) |
| MobileSAM | Click-to-segment, fast mode | Implemented: `int-mobilesam` | Section 4.5; [interactive.md](models/interactive.md) |
| SAM-HQ | Click-to-segment with fine edges | Implemented: `int-samhq` (experimental) | [interactive.md](models/interactive.md) |
| SegGPT | Regions in context: the labelled masks are the prompt | Implemented: `sem-matching-seggpt` | [segmentation.md](models/segmentation.md) |
| FROST | Regions by a density ratio on DINOv3 patches | Implemented: `sem-matching-frost` | [segmentation.md](models/segmentation.md) |
| INSID3 | Regions by prototypes on DINOv3 patches (own implementation in its style) | Implemented: `sem-matching-insid3` (experimental) | Section 4.3 |
| No-Time-to-Train | Detection and objects by example with SAM 2.1 and DINOv2 (own implementation) | Implemented: `det-matching-ntt`, `ins-matching-ntt` | Section 4.4 |
| OWLv2 | Detection by example, image-conditioned (no text) | Implemented: `det-matching-owlv2` (experimental) | [detection.md](models/detection.md) |
| RF-DETR | Fine-tuned detector, and its segmentation head for objects | Implemented: `det-finetune-rfdetr`, `ins-finetune-rfdetr` (experimental) | Section 4.4; [detection.md](models/detection.md) |
| D-FINE | Fine-tuned detector, second DETR family | Implemented: `det-finetune-dfine` (experimental) | [detection.md](models/detection.md) |
| DEIMv2 | Fine-tuned detector, third DETR family, sizes from 0.5 to 3.6 M parameters | Implemented: `det-finetune-deimv2`, Atto to N (experimental) | [detection.md](models/detection.md) |
| Mask R-CNN | Fine-tuned instance masks | Implemented: `ins-finetune-maskrcnn` (experimental) | [segmentation.md](models/segmentation.md) |
| U-Net (`segmentation_models_pytorch`, ResNet or EfficientNet encoder) | Fine-tuned regions | Implemented: `sem-finetune-unet` (experimental) | [segmentation.md](models/segmentation.md) |
| SegFormer (`transformers`, B0 to B2, ADE20K weights) | Fine-tuned regions | Implemented: `sem-finetune-segformer` (experimental, research only) | [segmentation.md](models/segmentation.md) |
| GF-SAM | Regions from a graph over matched DINOv2 patches prompting SAM 2.1 (own implementation in its style) | Implemented: `sem-matching-gfsam` (experimental) | [segmentation.md](models/segmentation.md) |
| Imagenette (penalty images of EfficientAD) | Repo Apache-2.0; the images are a subset of ImageNet: ImageNet terms of access, non-commercial research and educational use | **Research only** | No | [ImageNet](https://www.image-net.org/download), [repo](https://github.com/fastai/imagenette) |
| Matcher | Regions by one-shot patch matching with SAM 2.1 (own implementation in its style; academic-only licence) | Implemented: `sem-matching-matcher` (experimental, research only) | [segmentation.md](models/segmentation.md) |
| SANSA | Few-shot regions with small adapters on SAM 2 Large | Implemented: `sem-matching-sansa` (experimental) | [segmentation.md](models/segmentation.md) |

#### Not included

| Network | Purpose it would have had | Status | Reason (as written in the repository) |
|---|---|---|---|
| YOLOE / Ultralytics YOLO | Detection | Not included | "AGPL-3.0": section 8; [detection.md](models/detection.md#networks-not-included) |
| SAM 3 | Click-to-segment, detection by exemplars | Not included | Gated licence, 0.9 B parameters, "later and behind a gate": sections 4.4, 4.5 and 8; [interactive.md](models/interactive.md#networks-not-included) |
| EdgeSAM | Click-to-segment, fast mode | No family | NTU S-Lab License, "not permissive", "flag the licence": sections 4.5 and 8 |
| XRay-DINO, Cell-DINO | Domain backbones | Not included | Medical and microscopy only, left out on purpose; the licence is recorded in section 8 |
| DINO-X, T-Rex2, Grounding DINO 1.5 / 1.6 | Open-vocabulary detection | Not included | "Cloud API only": data leaves the machine, section 8; [detection.md](models/detection.md#networks-not-included) |
| faiss, NNCF | Vector search; quantisation | Not included | "out of scope": section 2.3 (exact NumPy search is already fast enough) |
| ProbCover | Active learning, cold start | Not used | k-means centroids beat it in round 1 and it is "sensitive to radius": section 6 |
| TDA, DPE, BoostAdapter | Test-time adaptation | Not used | "needs class names as text, only does CLIP classification", limited gain and worse calibration: section 5 |
| Dinomaly2 | Anomaly, successor of Dinomaly | Watched | Preview code (Apache-2.0), no released weights: [anomaly.md](models/anomaly.md#networks-not-included) |
| DEIMv2 S to X | Fine-tuned detection | Not included | DINOv3-based backbones: heavier and the range of D-FINE and RF-DETR; Atto to N are implemented: [detection.md](models/detection.md#networks-not-included) |
| RT-DETRv4 | Fine-tuned detection | Not included | Duplicates RF-DETR and D-FINE: [detection.md](models/detection.md#networks-not-included) |
| Future tasks (pose, oriented boxes, panoptic, counting, OCR, depth, retrieval) | New annotation types | Not included | Need a new annotation kind each; candidates and licences in [models/README.md](models/README.md#6-possible-future-tasks) |
| Segmentation candidates (Mask2Former, OneFormer, MaskDINO, PerSAM, VRP-SAM, FSSDINO, RMBG and others) | Regions and objects | Not included | One reason per network (licence, gated weights, no code, duplicate): [segmentation.md](models/segmentation.md#networks-not-included) |
| Classification candidates (pathology models, Franca, I-JEPA, MAE, MetaCLIP, EVA-02 CLIP and others) | Memory classification | Not included | Gated weights, or duplicates of a family above: [classification.md](models/classification.md#networks-not-included) |
| Anomaly candidates (FastFlow, CFlow, UFlow, RD4AD, UniAD, DRAEM and others) | Anomaly | Not included | Same function as a family above, no downloadable weights or unclear licence: [anomaly.md](models/anomaly.md#networks-not-included) |
| Detection candidates (YOLOv9, YOLOv10, YOLO-World, RTMDet, Co-DETR, Detic and others) | Detection | Not included | Licence (GPL or AGPL), duplicates or little gain: [detection.md](models/detection.md#networks-not-included) |
| TinySAM, SlimSAM, RepViT-SAM, Segment-and-Track-Anything, OpenWorldSAM | Click-to-segment | Not included | Same class as MobileSAM, AGPL-3.0, or not a click prompt: [interactive.md](models/interactive.md#networks-not-included) |

---

## 4. Methods per functionality

### 4.1 Classification

- **Approach**: DINOv2 global embedding, optional 2x2 tiling + global with max-pooling of per-tile scores, then an
  automatic head: prototype (up to 3 examples per class), ridge (at least 3 per
  class), logistic regression as a comparison. The head is chosen by cross-validation on the support set.
- **Growth**: a new label is a new vector in the support; a new class is a new column; the refit is fast.
- **Evidence**
  - SimpleCIL (prototype = mean of frozen pretrained embeddings) beats state-of-the-art class-incremental methods
    without any training on the target data [Fact, [2303.07338](https://arxiv.org/abs/2303.07338)].
  - RanPAC cuts final error by 20 to 62% across 7 class-incremental benchmarks with a ViT-B/16 [Fact,
    [2307.02251](https://arxiv.org/abs/2307.02251), NeurIPS 2023].
  - DINOv3: "few annotations and a linear model" give robust dense predictions with a frozen backbone [Fact,
    [2508.10104](https://arxiv.org/abs/2508.10104)].
  - CLIP/SigLIP zero-shot text is weak for concepts without a common name; visual prompts do better on rare
    objects [Fact, T-Rex2 [2403.14610](https://arxiv.org/abs/2403.14610)].
- **Practice** [Estimate]
  - Prototypes are more stable with 1 to 3 examples per class; ridge and logistic regression tend to win from
    about 5.
  - Resize to 224 erases small defects: use tiling or the patch path at 448 px.
  - Full fine-tuning beats a linear probe consistently only from about 50 to 100 images per class.

### 4.2 Anomaly and defects from normal images

- **Approach**: AnomalyDINO-style: k-NN of DINOv2 patches against a bank of patches from **normal** images; 448 px;
  top-1% aggregation; foreground mask. A new normal image adds patches to the bank and the threshold is recomputed.
- **Evidence** (MVTec AD, AnomalyDINO-S at 448 / 672 px, image AUROC) [Fact, [2405.14529 Tab. 2, 3, 5](https://arxiv.org/html/2405.14529)]

  | Shots | I-AUROC |
  |---|---|
  | 1 | 96.5 / 96.6 |
  | 4 | 97.6 / 97.7 |
  | 16 | 98.3 / 98.4 |

  PRO at 1 shot: 91.7 / 92.7. VisA 1-shot: 85.6 / 87.4 (APRIL-GAN, 91.2, is better); VisA full-shot 97.2 / 97.6.
  The paper finds ViT-S best on MVTec (simple scenes) and larger models better on VisA (complex scenes).
- **Caveats**
  - PatchCore reaches "up to 99.6" with all normal images but 83.4 at 1 shot [Fact, [2106.08265](https://arxiv.org/abs/2106.08265); AnomalyDINO Tab. 2].
  - MVTec AD 2: state of the art stays below 60% AU-PRO, so subtle high-resolution defects remain hard [Fact,
    [2503.21622](https://arxiv.org/abs/2503.21622)].
  - Anomaly says "abnormal", not "which defect". Which defect = crop the region and classify it with the
    prototype head [Estimate: composition].
  - Anomalib (Apache-2.0) includes AnomalyDINO since v2.3.0 [Fact, [repo](https://github.com/open-edge-platform/anomalib)];
    the app has its own implementation (`ano-anomalydino`), next to six other anomaly families (section 3.1).

### 4.3 Semantic regions (amorphous findings)

- **Approach**: dense head on DINOv2 patches (448 px gives a 32x32 grid): logistic regression or one-layer MLP per
  patch, patch label = mask fraction. Training-free alternative: k-NN over labelled patches. Bilinear upsampling
  plus optional edge refinement.
- **Evidence**
  - DINOv3 reports strong segmentation with a linear head on a frozen backbone; ADE20k linear S/16 = 47.0 [Fact].
  - INSID3 (frozen DINOv3, in context) gains +7.5 mIoU over SAM-based methods [Fact, [2603.28480](https://arxiv.org/abs/2603.28480)]; GF-SAM reaches 58.7 mIoU on COCO-20i 1-shot [Fact, [2410.06964](https://arxiv.org/abs/2410.06964)].
  - FSSDINO argues SAM 2/3 are not drop-in for few-shot segmentation that must distinguish classes [Fact,
    summary of [2602.07550](https://arxiv.org/html/2602.07550)].
- **Limits** [Estimate]: patch resolution (about 14 px at 448); diffuse borders give modest Dice and IoU even
  between humans; SAM tends to select the whole part or an arbitrary piece on diffuse stains, so brush and polygon
  tools are first class, not only click-to-segment.

### 4.4 Detection and instances by example

- **Approach**: (a) boxes derived from the dense or anomaly map (connected components): cheap, no new model;
  (b) training-free matching in the No-Time-to-Train style with SAM 2.1 + DINOv2, as a **batch job**, best on GPU.
- **Evidence**
  - No-Time-to-Train: 36.8 nAP on COCO 30-shot, **22.4 average on CD-FSOD** with SAM2-L + DINOv2-L; code Apache-2.0
    [Fact, [2507.02798](https://arxiv.org/abs/2507.02798)]. Expect less with tiny/small models [Estimate].
  - FSOD-VFM: 31.6 on CD-FSOD at 10 shots; component licence unverified [Fact,
    [2602.03137](https://arxiv.org/abs/2602.03137)].
  - Visual prompt alone is weak out of domain: MQ-GLIP image-only 6.4 vs 33.6 for fine-tuned GroundingDINO on
    RF100-VL 10-shot [Fact, [2505.20612](https://arxiv.org/html/2505.20612v4)].
  - CD-FSOD: DE-ViT 34.0 nAP on COCO 10-shot but 5.9 mAP average in target domains without fine-tuning, 25.2 with
    it [Fact, [2309.12969](https://arxiv.org/abs/2309.12969), [2402.03094](https://arxiv.org/abs/2402.03094)].
  - NEU-DET (steel defects): the paper's CD-ViTO reaches 12.8; best in its Table 1 is Distill-cdfsod 21.1; a later
    method reaches 23.7 [Fact, CD-FSOD Tab. 1, [FSOD-VFM Tab. 3](https://arxiv.org/html/2602.03137)].
  - SAM 3 with exemplars: ODinW13 61.0 to 71.8 AP at 10-shot; RF100-VL 15.2 to 36.5 [Fact, [2511.16719](https://arxiv.org/html/2511.16719)];
    LVIS mask AP 48.5 (Table 1; 48.8 appears only in the introduction). Gated licence, 0.9 B parameters: later and
    behind a gate.
  - Fine-tuning with 10 examples gives a large gain over zero-shot (RF100-VL 15 to 36 AP, CD-FSOD 5.9 to 25.2).
  - NTIRE 2025 and 2026 CD-FSOD winners used fine-tuned GroundingDINO, pseudo-labels and synthetic data [Fact,
    [2504.10685](https://arxiv.org/html/2504.10685v1), [2604.11998](https://arxiv.org/html/2604.11998v1)].
- **Detector retraining**: RF-DETR Nano to L (Apache-2.0; XL/2XL under PML 1.0). Avoid Ultralytics/YOLOE (AGPL-3.0).

### 4.5 Interactive annotation (click-to-segment)

- **Architecture**: the image encoder runs **once per image** and its embedding is cached on disk (key = image
  hash + model); each click or box runs only the prompt encoder + mask decoder (about 4 M parameters; light next to the
  image encoder, so a click answers at once even on a CPU [Estimate]).
- **Candidates**

  | Model | Licence | Size | Notes |
  |---|---|---|---|
  | **SAM 2.1 tiny / small** | Apache-2.0 (code and weights) | 38.9 M (tiny) | Default. SAM 2.1-B+ 61.9 mIoU on SA-23 1-click [Fact, via EdgeTAM]; official OpenVINO notebook [Fact] |
  | MobileSAM | Code Apache-2.0; weights terms [Verify] | 9.66 M | Fast mode; COCO mask AP 39.4 vs 46.1 [Fact, [EdgeSAM table](https://github.com/chongzhou96/EdgeSAM)]; ONNX export script |
  | EfficientSAM Ti/S | Apache-2.0 [Verify weights] | n/a | Official ONNX and OpenVINO notebook [Fact] |
  | EfficientViT-SAM L0 | Apache-2.0 | 34.8 M | COCO 45.7 mAP with ViTDet boxes [Fact, [HF](https://huggingface.co/mit-han-lab/efficientvit-sam)]; CPU unmeasured |
  | EdgeTAM | Apache-2.0 | n/a | SA-23 55.5; useful if video enters scope [Fact] |
  | EdgeSAM | NTU S-Lab License 1.0 (not permissive) | 9.6 M | Research only, flag the licence |
  | SAM 3 | SAM License (gated) | 0.9 B | Later, GPU, behind a gate |

- **Tool order by value** [Estimate]: box to mask; positive/negative clicks; brush, eraser, polygon for amorphous
  regions; "accept the dense pre-mask and fix with brush"; mask to simplified polygon for COCO export.

### 4.6 Periodic fine-tuning

Light fine-tuning (last blocks or LoRA of the backbone, with full replay) wins once there are dozens of labels
[Fact, NTIRE and RF100-VL results above]. Trigger: "N new labels since the last version" plus a verdict on the
check set; never automatic. Cost [Estimate]: ViT-S, 50 images x 20 epochs at 224 px, about 1000 forward-backward
steps: heavy on a CPU and far lighter on a GPU; detector fine-tuning on a CPU is heavier still (GPU
recommended).

---

## 5. Continual learning in practice

| Option | Forgetting | Maturity |
|---|---|---|
| **Growing prototype / k-NN memory** (frozen backbone) | None: the backbone does not change | **Practical** (SimpleCIL, RanPAC) |
| Light head refitted on all cached embeddings | None: refits on everything | **Practical** |
| **Periodic fine-tuning with replay** | Controlled by replay and a fixed check set | **Practical** (what industry does with model versions) |
| Active learning | n/a | **Practical** |
| Pure class-incremental (EWC, LwF, iCaRL, L2P, CODA-Prompt) | What they try to reduce; they still lose to replay when data can be kept | Research; not needed when all data is kept [Estimate] |
| Online, image-by-image backbone updates | High risk | Research |

Test-time adaptation (TDA, DPE, BoostAdapter) is discarded: it needs class names as text, only does CLIP
classification, and a NeurIPS 2025 benchmark shows limited gain and worse calibration [Fact, [2506.24000](https://arxiv.org/abs/2506.24000)].
A labelled memory does the same job more safely [Estimate].

**What to store** (details in [ARCHITECTURE.md](ARCHITECTURE.md))

| Item | Key | Note |
|---|---|---|
| Images | SHA-256 of content | Dedupe, aliases |
| Global embeddings | image + extractor fingerprint | fp32, L2-normalised, disposable |
| Patch embeddings | same, only for dense/anomaly | fp16, on demand, LRU |
| SAM encoder cache | image + model | on demand, LRU |
| Support set | derived from human-reviewed labels | accepted-in-batch labels excluded by default |
| Model versions | immutable `m<N>` with card and fingerprints | head only (kB to MB) |
| Check set | frozen ids + fingerprint | never enters the support |

**When to refit**: the head on every label change (fast); the anomaly bank on every new normal image;
fine-tuning only on request.

**Regression control**
- Classification: exact McNemar on the same check images plus a paired cluster bootstrap on the primary metric.
  With a small check set these rarely reject, so the default verdict is "no clear difference", which is correct.
- Dense, anomaly, detection: paired bootstrap by group; "better" only if the 95% interval is above zero.
- Floors: exact two-sided McNemar needs at least 6 one-sided discordant pairs (6 to 0 gives p = 0.031; 5 to 0
  gives 0.0625). Wilson interval for 10 of 10 correct is 72 to 100%, for 7 of 10 it is 40 to 89%: tiny check sets
  mostly cannot decide, and the UI says so.
- Under about 30 labelled images: repeated cross-validation on the support, shown as "very uncertain estimate".

**"Don't know", novelty and drift**
- Novelty score = k-NN distance to the labelled support in normalised embedding space; simple, non-parametric and
  strong: it cut FPR at 95% TPR by 24.77% relative to SSD+ on ImageNet [Fact, [Sun et al., ICML 2022](https://arxiv.org/abs/2204.06507)].
- Three levels: **Likely**, **Uncertain**, **Don't know** (distance above a threshold, margin below a threshold,
  the rest). The threshold calibrates only the in-distribution side, so "Don't know" is a heuristic, not a
  guarantee. With few labels, thresholds are fixed and documented, and active from 5 examples per class.
- Drift: fraction of "Don't know" per imported batch against the baseline, shown as an indication, not a test.
- New class: the user creates it and labels 1 to 3 examples; the prototype or ridge column enters at once, and the
  nearest "Don't know" images become the first suggestions [Estimate; base SimpleCIL/RanPAC].

---

## 6. Active learning on embeddings

| Evidence | Finding | Source |
|---|---|---|
| TypiClust (ICML 2022) | Low budget: pick **typical** (dense) examples; high budget: atypical. 10 labels on CIFAR-10 chosen this way take semi-supervised methods to 93.2%, +39.4 over random | [Fact, 2202.02794](https://arxiv.org/abs/2202.02794) |
| ProbCover (NeurIPS 2022) | Maximises coverage of delta-balls; low-budget state of the art at the time; sensitive to radius | [Fact, 2205.11320](https://arxiv.org/abs/2205.11320) |
| Gupte et al., TMLR 2024 (DINOv2, OpenCLIP) | Cold start: **k-means centroids** beat random by a wide margin in round 1 (CIFAR100 72.4 vs about 48) and beat TypiClust (64.6) and ProbCover (62.3). The advantage fades after a few rounds (+24.4 at t=1, +3.7 at t=4, about 0 at t=16). From round 2, uncertainty becomes competitive, then better; uncertainty + clustering helps most early | [Fact, 2401.14555](https://arxiv.org/html/2401.14555v2), Tab. 1 to 3 |
| MedCAL-Bench (2025), medical cold start | No strategy always wins; **random stays a strong competitor**; DINO is the most reliable extractor for segmentation | [Fact, 2508.03441](https://arxiv.org/html/2508.03441v1); preprint |

**Recipe** [Estimate, based on the sources above]

| Moment | Strategy |
|---|---|
| Round 0 (no labels) | k-means with K = budget on the embeddings; label the image nearest each centroid |
| Rounds 1 to 2 | Centroids among the unlabelled + 20% random as a safeguard |
| Round 3 onward | Margin (or "Don't know") candidates, then k-means among candidates, one per cluster (DropQuery-like uncertainty + diversity) |
| Always | Show the strategy used; log the check metric after each round so the user can see whether active learning beats random |

ProbCover is not used. The check set is a **random** stratified sample, never built from
centroids (centroids pick the most typical images and inflate the metric); k-means only suggests what to label
outside it.

---

## 7. Evaluation protocol

### 7.1 Metrics (primary metric fixed before seeing data)

| Functionality | Primary | Also reported |
|---|---|---|
| Classification | macro-F1 | balanced accuracy, per-class recall, coverage vs accuracy ("Don't know") |
| Detection | mAP50 | mAP50-95 (informative) |
| Instance mask | mask mAP50 | n/a |
| Semantic segmentation | mIoU | Dice, per-class IoU |
| Anomaly | image AUROC | AUPRO at FPR 30%, pixel AUROC, F1 at the chosen threshold |

### 7.2 Benchmark protocol (offline, public data)

1. **k-shot curves**: k in {1, 3, 5, 10, 20, 50} per class (anomaly: k normal images); 5 sampling seeds; fixed
   official test set; mean and standard deviation.
2. **Fixed comparisons**: heads (prototype, ridge/RanPAC, logistic regression, k-NN); backbones (ViT-S vs ViT-B, and
   later DINOv3 behind the gate); resolution (224, 448, tiling); ceiling (light fine-tuning).
3. **Continual simulation**: data arrives in batches of 10; measure on the fixed test set after each batch; a new
   class appears in batch 3; report the curve and forgetting (drop of the old class).
4. **Active learning**: random vs centroids vs TypiClust vs margin + diversity; 10 labels per round, 5 rounds,
   5 seeds.
5. **OOD**: leave one class out and measure FPR at 95% TPR of the k-NN distance.
6. **Timing**: median of 50 runs after warm-up with fixed threads, per device: extraction, fit, prediction, SAM
   encoder and decoder. Replaces every [Estimate] above.
7. **Implementation validation**: reproduce AnomalyDINO 1-shot on 3 MVTec AD categories (target about 96 to 97
   I-AUROC) before the anomaly feature ships; for classification, DTD or KolektorSDD2 at k=10 against a
   scikit-learn logistic-regression baseline on the same embeddings, with the difference documented.

### 7.3 Product-level check set (inside the app)

- Random sample, **stratified by class and by group** (near-duplicates share a group); about 20% with a per-type
  floor; labelled **blind** (no model suggestion shown); never used to tune the head, lambda, the threshold or the
  "risk" slider (those use cross-validation on the support).
- Cross-validation on the support is also group k-fold, otherwise the learning curve leaks.
- Floors [Estimate]: classification at least 10 per class (at least 5 only to show a number marked very
  uncertain); detection at least 30 to 50 instances per class; segmentation at least 20 images with masks; anomaly
  at least 10 defective and 20 normal.
- Peeking: the verdict shows how many candidates were evaluated on this check set; from 5 candidates "better"
  is downgraded to "better, but many candidates tested".

### 7.4 Public datasets

Licences read on the official page unless marked. Datasets are never redistributed in the repository: only
download scripts and seeds.

| Dataset | Use | Size | Licence | Status |
|---|---|---|---|---|
| **MVTec AD** | Anomaly, 15 categories, pixel masks | over 5000 images | CC BY-NC-SA 4.0 | [Fact, official](https://www.mvtec.com/company/research/datasets/mvtec-ad): research only |
| **MVTec AD 2** | Hard anomaly, 8 scenarios | over 8000 | CC BY-NC-SA 4.0 | [Fact, official](https://www.mvtec.com/company/research/datasets/mvtec-ad-2) |
| **VisA** | Anomaly and segmentation, 12 objects | 10,821 (1200 anomalous) | **CC BY 4.0** | [Fact, repo](https://github.com/amazon-science/spot-diff): most permissive |
| **KolektorSDD2** | Defect classification + masks | 3335 (356 defective) | CC BY-NC-SA 4.0 | [Fact, official](https://www.vicos.si/resources/kolektorsdd2/) |
| KolektorSDD | Same, small | 399 (52 defective) | CC BY-NC-SA 4.0 | [Fact, official](https://www.vicos.si/resources/kolektorsdd/) |
| **NEU-CLS / NEU-DET** | Steel defect classification (6x300) and detection (200x200) | 1800 | No licence stated, citation requested | [Verify] |
| GC10-DET | Metal defect detection, 10 classes | about 2300 to 3570 | Mirrors disagree | [Verify] |
| Magnetic Tile | Defect saliency, 6 classes | small | No licence stated | [Verify] |
| DAGM 2007 | Synthetic texture defects, 10 classes | n/a | CC BY 4.0 per a search snippet | [Verify] |
| **DTD** | Texture classification, 47x120 | 5640 (about 625 MB) | Official page inaccessible; mirrors disagree | [Verify]: treat as research only |
| **Kvasir-SEG** | Medical segmentation, irregular borders | 1000 (about 46 MB) | Research and education; commercial needs permission | [Fact, repo](https://github.com/DebeshJha/Kvasir-SEG) |
| ISIC 2018 Task 1 | Skin lesion segmentation | 2594 train | Terms not read | [Verify] |
| MoNuSeg | Instance (nuclei) | 30 train images | CC BY 4.0 on Zenodo | [Verify on official page] |
| BUSI | Breast ultrasound: classes + masks | 780 | Not confirmed | [Verify] |

**Minimal set** (small to download, covers every functionality): DTD (texture classification), KolektorSDD2 (defect by
image and amorphous mask), VisA or 3 to 4 MVTec AD categories (anomaly), Kvasir-SEG (amorphous medical region),
NEU-DET (detection, if the licence is clarified). All fit research use. The downloadable sample project uses
public-domain or redistributable images with source and licence shown on screen.

---

## 8. Model and package licences

Continuous Learning is under the Apache-2.0 licence. Some optional model families have their own licences, some of
them for research and other non-commercial use only: they are listed in the table below, their weights or model code
are downloaded only after the person accepts them, and the licence is recorded in the card of every version. The
third-party code included in the project is listed in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

| Model / package | Licence | Type | Commercial later | Source |
|---|---|---|---|---|
| DINOv2 code and main weights (`lvd142m`) | Apache-2.0 | Permissive | OK | [repo](https://github.com/facebookresearch/dinov2) |
| DINOv2 XRay-DINO, Cell-DINO | FAIR Noncommercial / CC-BY-NC | **Research only** | No; domain models, left out on purpose | same |
| DINOv3 | DINOv3 License (Meta): royalty-free, non-transferable, bars ITAR and military use, indemnity clause; gated | Custom | Silent; needs legal review | [LICENSE.md](https://raw.githubusercontent.com/facebookresearch/dinov3/main/LICENSE.md) |
| SAM 2 / 2.1 | Apache-2.0 (+1 BSD-3 file) | Permissive | OK | [repo](https://github.com/facebookresearch/sam2) |
| SAM 3 / 3.1 | SAM License (Meta, 2025-11-19): code and weights; bars ITAR and military use; gated | Custom | Silent; needs legal review | [LICENSE](https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE) |
| OWLv2 | Apache-2.0 | Permissive | OK | [HF](https://huggingface.co/google/owlv2-base-patch16-ensemble) |
| AnomalyDINO (original repo) | Apache-2.0 | Permissive | OK | [repo](https://github.com/dammsi/AnomalyDINO) |
| Anomalib | Apache-2.0 | Permissive | OK | [repo](https://github.com/open-edge-platform/anomalib) |
| No-Time-to-Train | Code Apache-2.0 (paper CC BY-NC-SA) | Permissive | OK (code) | [repo](https://github.com/miquel-espinosa/no-time-to-train) |
| INSID3 | Code Apache-2.0; DINOv3 weights | Mixed | Depends on DINOv3 | [repo](https://github.com/visinf/INSID3) |
| RF-DETR | Apache-2.0 (Nano to L); PML 1.0 (XL/2XL) | Permissive / custom | OK for Nano to L only | [docs](https://rfdetr.roboflow.com/latest/) |
| D-FINE | Apache-2.0 (code and COCO weights) | Permissive | OK; the Objects365 weights are not offered | [GitHub](https://github.com/Peterande/D-FINE) |
| MobileSAM | Code Apache-2.0; weights MIT | Permissive | OK | [repo](https://github.com/ChaoningZhang/MobileSAM) |
| SAM-HQ | Code and weights Apache-2.0 | Permissive | OK | [repo](https://github.com/SysCV/sam-hq) |
| EfficientSAM, SlimSAM | Code Apache-2.0; weight terms [Verify] | n/a | [Verify]; no family | repos |
| EdgeSAM | NTU S-Lab License 1.0 | Non-permissive | No | [repo](https://github.com/chongzhou96/EdgeSAM) |
| DEIMv2 | DEIMv2 License: no commercial use; third-party parts keep their licences | Research only | No; its code is not included, it is downloaded at a pinned commit after the licence is accepted | [repo](https://github.com/Intellindust-AI-Lab/DEIMv2) |
| Sapiens | CC BY-NC 4.0 | Research only | No | [repo](https://github.com/facebookresearch/sapiens) |
| Depth Anything V2 / 3 | Code Apache-2.0; Small (V2, V3 also Base) Apache-2.0, larger sizes CC BY-NC 4.0 | Mixed | Small models only | [V2](https://github.com/DepthAnything/Depth-Anything-V2), [V3](https://github.com/ByteDance-Seed/Depth-Anything-3) |
| Matcher | BSD-2, academic use only | **Research only** | No | [repo](https://github.com/aim-uofa/Matcher) |
| YOLOE / Ultralytics | AGPL-3.0 | Strong copyleft | Only with commercial licence or open code | [repo](https://github.com/THU-MIG/yoloe) |
| GF-SAM | MIT code, Apache-2.0 weights | Permissive | OK | [repo](https://github.com/ANDYZAQ/GF-SAM) |
| MuSc | MIT code, commercial terms on request; weights Apache-2.0 | Custom | Needs a commercial licence from the authors | [repo](https://github.com/HUST-SLOW/MuSc) |
| FSOD-VFM (UPN) | **Unverified** | n/a | n/a | n/a |
| DINO-X, T-Rex2, Grounding DINO 1.5/1.6 | Cloud API only | n/a | Data leaves the machine; not used | [API](https://github.com/IDEA-Research/DINO-X-API) |
| SegFormer (fine-tuning, `nvidia/segformer-*`) | NVIDIA Source Code License: research and non-commercial use | **Research only** | No | [model card](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) |
| SegGPT | Code MIT; weights Apache-2.0 | Permissive | OK | [HF](https://huggingface.co/BAAI/seggpt-vit-large) |
| SANSA | MIT (adapters); SAM 2 weights Apache-2.0 | Permissive | OK | [repo](https://github.com/ClaudiaCuttano/SANSA) |
| FROST | Code Apache-2.0; DINOv3 weights | Mixed | Depends on DINOv3 | [repo](https://github.com/jhpark-ai/FROST) |
| Dinomaly | Apache-2.0 | Permissive | OK | [repo](https://github.com/guojiajeremy/Dinomaly) |
| EfficientAD | Apache-2.0; the penalty images come from ImageNet (terms of access: non-commercial research and education) | **Research only** | No | [anomalib](https://github.com/open-edge-platform/anomalib) |
| BioCLIP 2, OpenCLIP (LAION CLIP ViT-B/16) | MIT | Permissive | OK | [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) |
| PE Core, SigLIP 2, TIPS | Apache-2.0 | Permissive | OK | [PE](https://huggingface.co/timm/vit_pe_core_small_patch16_384.fb), [SigLIP 2](https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli), [TIPS](https://github.com/google-deepmind/tips) |
| Mask R-CNN (torchvision) | Code BSD-3-Clause; COCO weights licence not stated by torchvision | Custom | Unverified | [repo](https://github.com/pytorch/vision) |
| faiss | MIT (wheel may bundle OpenBLAS, BSD-3) | Permissive | OK | [repo](https://github.com/facebookresearch/faiss) |

The default stack uses only Apache-2.0 or MIT components. DINOv3 and SAM 3 stay behind a licence gate: gated
download with a token stored in the OS keyring, and approval by the organisation's IT before use.

---

## 9. What is hype and what is proven

| Claim | Verdict | Evidence |
|---|---|---|
| Foundation embeddings + linear head or prototype work with few labels | **Proven** | DINOv3 paper; SimpleCIL / RanPAC |
| Anomaly detection with a few normal images localises defects | **Proven** on MVTec/VisA; hard on MVTec AD 2 | AnomalyDINO 96.6 1-shot; MVTec AD 2 below 60% AU-PRO |
| "Tell me which defect" | **Partial** | Needs examples of each type; composition anomaly + prototype [Estimate] |
| Visual exemplars beat text for rare concepts | **Proven** | T-Rex2; SAM 3 (+10 to +20 AP+ over T-Rex2 with 1 exemplar, a metric specific to exemplars) |
| Fine-tuning with 10 examples gives a big gain over zero-shot | **Proven** | SAM 3 RF100-VL 15.2 to 36.5; DE-ViT CD-FSOD 5.9 to 25.2 |
| Click-to-segment is interactive | **Realistic** with a cached encoder | Light decoder; the tiny encoder is the heavy step on a CPU, but it runs once per image [Estimate] |
| Segment amorphous regions with few masks | **Useful as coarse pre-annotation** | Patch resolution; diffuse borders |
| Detect abstract instances from 10 examples | **Weak** | CD-FSOD 22.4 (large models, GPU); NEU-DET at most 23.7; image-only prompt 6.4 on RF100-VL |
| Open-vocabulary detector finds anything from text | **Hype** for abstract concepts | CD-FSOD: Detic 2.2 mAP average out of domain |
| Few-shot on COCO equals few-shot on my domain | **Hype** | DE-ViT 34.0 on COCO vs 5.9 on CD-FSOD |
| Continual learning without forgetting, online, without keeping data | **Research** | Pure class-incremental methods still lose to replay |
| Learns continuously as memory + head refit | **Realistic** | All data is kept |
| Generalises to the larger set | **Depends on drift** | Hence "Don't know" and the "this batch looks different" alert |
| Text / zero-shot solves abstract concepts | **Hype** | Out of scope and weak |
| One model solves classification, detection and segmentation few-shot in any domain | **Hype** | No benchmark supports it |
| Large foundation model (SAM 3) interactive on a CPU | **Not viable** | 0.9 B parameters; a community CPU export is slow per image [Verify] |

---

## 10. Open items [Verify]

1. Done: every family was measured through the application on public datasets, with the application's own measure
   and its 95 % interval: classification (https://github.com/karemdm/continuous-learning/issues/1102), anomaly (https://github.com/karemdm/continuous-learning/issues/1136), detection (https://github.com/karemdm/continuous-learning/issues/1135), instance
   segmentation (https://github.com/karemdm/continuous-learning/issues/1104) and semantic regions with click-to-segment (https://github.com/karemdm/continuous-learning/issues/1133). The results are in the
   "Measured through the application" section of each type document in `docs/models/`.
2. Licences without an official page read: DTD, NEU, GC10-DET, ISIC 2018, BUSI, MoNuSeg, DAGM.
3. Weight terms: ONNX Runtime LICENSE, MobileSAM, EfficientSAM, SlimSAM, SAM-HQ.
4. OpenVINO iGPU on Windows for the chosen version; the matched ORT and OpenVINO EP pair.
5. TypiClust and ProbCover on real project data (the cited conclusions are from natural images).
6. Fair DINOv2-S vs DINOv3-S comparison under the same protocol.
7. Optimal random-projection size M, minimum useful check-set size, and Cholesky cost per device: all by `bench`.

## Main sources

- CanViT CPU latency (Appendix F, Tab. 16): https://arxiv.org/html/2603.22570v3
- AnomalyDINO: https://arxiv.org/html/2405.14529; MVTec AD 2: https://arxiv.org/abs/2503.21622
- DINOv2: https://github.com/facebookresearch/dinov2; DINOv3 model card: https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md
- RanPAC: https://arxiv.org/abs/2307.02251; SimpleCIL: https://arxiv.org/abs/2303.07338
- k-NN OOD: https://arxiv.org/abs/2204.06507
- TypiClust: https://arxiv.org/abs/2202.02794; ProbCover: https://arxiv.org/abs/2205.11320
- Active learning with foundation models: https://arxiv.org/html/2401.14555v2; MedCAL-Bench: https://arxiv.org/html/2508.03441v1
- SAM 2: https://github.com/facebookresearch/sam2; SAM 3: https://arxiv.org/abs/2511.16719
- No-Time-to-Train: https://arxiv.org/abs/2507.02798; FSOD-VFM: https://arxiv.org/abs/2602.03137
- CD-FSOD: https://arxiv.org/abs/2402.03094; DE-ViT: https://arxiv.org/abs/2309.12969; RF100-VL: https://arxiv.org/html/2505.20612v4
- INSID3: https://arxiv.org/abs/2603.28480; GF-SAM: https://arxiv.org/abs/2410.06964; FSSDINO: https://arxiv.org/html/2602.07550
- PatchCore: https://arxiv.org/abs/2106.08265; Anomalib: https://github.com/open-edge-platform/anomalib
- MobileSAM: https://github.com/ChaoningZhang/MobileSAM; EdgeSAM: https://github.com/chongzhou96/EdgeSAM; EdgeTAM: https://github.com/facebookresearch/EdgeTAM
- Datasets: https://www.mvtec.com/company/research/datasets, https://github.com/amazon-science/spot-diff, https://www.vicos.si/resources/kolektorsdd2/, https://github.com/DebeshJha/Kvasir-SEG
