# Models

How Continuous Learning organises its models: what each **functionality** does, which **approaches** exist for it,
which **families** of networks implement each approach, and the contract every family follows so new ones can be
added without touching the core. Per-functionality details:
[classification](classification.md), [detection](detection.md), [segmentation](segmentation.md),
[anomaly](anomaly.md), [interactive](interactive.md). How every model is measured: [evaluation](evaluation.md). Image tasks not covered yet: [Possible future tasks](#6-possible-future-tasks).

## 1. Taxonomy

```mermaid
flowchart LR
  F["Functionality<br/>what the person wants"] --> A["Approach<br/>how it learns"]
  A --> M["Family<br/>which network"]
  M --> V["Variant<br/>size, weights"]
  V --> P["Parameters<br/>typed, device-aware"]
```

| Level | Meaning | Examples |
|---|---|---|
| **Functionality** | The output the person gets. Equals an annotation type of a project (*Type* in the interface). | `classification`, `detection`, `segmentation`, `anomaly`; plus `interactive`, an annotation helper that is not an annotation type and produces no model versions |
| **Approach** | How the family learns from the project's data. Decides cost, continual-learning behaviour and the data it needs. | `memory` (frozen embeddings + light head), `matching` (training-free, reference examples matched at prediction), `finetune` (weights updated with full replay), `normal_only` (learns "normal" from images without defects), `derived` (output computed from another functionality's output, no new network) |
| **Family** | One network family implementing one approach for one functionality. Unique id. | `cls-memory-dinov2`, `det-finetune-rfdetr`, `ano-anomalydino` |
| **Variant** | A size or weight set of the family. | DINOv2 ViT-S/14 or ViT-B/14; SAM 2.1 tiny, small, base+, large; RF-DETR Nano to Large |
| **Parameters** | Typed hyper-parameters the family exposes, with device-aware defaults. | resolution, head type, lambda selection, epochs, learning rate, k neighbours |

Shared networks (a DINOv2 backbone used by a classifier, an anomaly family and a dense head) are **components**: a
family references components; components own weights and the embedding cache key (`extractor_fp`). Two families
that use the same component at the same preprocessing share one cache.

### 1.1 Overview of families

Every family below has a manifest and a worker and can be used in the application. Those marked experimental
(`maturity` in the manifest) are offered under "More families". The families with a card are listed in the
table; the shared networks are **components** (`dinov2`, `dinov2reg`, `dinov3`, `siglip2`, `pe`, `bioclip`, `tips`, `openclip`, `convnext`, `efficientnet`, `resnet`,
`wideresnet`, `efficientad`, `imagenette`, `sam2`, `sam21`, `mobilesam`, `samhq`, `sansa`, `seggpt`, `owlv2`, `rfdetr`, `rfdetr-seg`,
`dfine`, `deimv2`, `maskrcnn`) with their consented weights download. Besides the backbones and segmenters, a component can be a
detector (`owlv2`, `rfdetr`, `rfdetr-seg`, `dfine`, `deimv2`, `maskrcnn`), the teacher of EfficientAD (`efficientad`) or a
dataset (`imagenette`: the penalty images of EfficientAD).

- Classification by examples: `cls-memory-dinov2`, `cls-memory-dinov3`, `cls-memory-siglip2`, `cls-memory-pe`, `cls-memory-bioclip2`, `cls-memory-tips` and `cls-memory-timm` (DINOv2, DINOv3, SigLIP 2, Perception Encoder Core, BioCLIP, TIPS or
  ConvNeXt / EfficientNet embeddings, [classification.md](classification.md#the-family-cls-memory-dinov2-available)).
- Classification by fine-tuning: `cls-finetune-timm` (EfficientNet-B0 or DINOv2 ViT-S/14) and `cls-finetune-dinov2`
  (DINOv2 ViT-B/14 with LoRA or its last blocks).
- Detection: `det-matching-ntt` (by example with SAM 2.1 and DINOv2, no training), `det-matching-owlv2`,
  `det-finetune-rfdetr`, `det-finetune-dfine`, `det-finetune-deimv2` and `det-derived-regions`, see [detection.md](detection.md#families).
- Objects: `ins-matching-ntt`, `ins-derived-boxsam` and `ins-finetune-rfdetr` (the segmentation head of RF-DETR, experimental), see [segmentation.md](segmentation.md).
- Regions: `sem-memory-dense` (DINOv2 patches), `sem-matching-patchknn` (the same patches voted by their nearest
  labelled patches), `sem-matching-insid3` (DINOv3 patches matched to the mean patch of each class),
  `sem-matching-sansa` (SAM 2 with the SANSA adapters follows the region of a few of your masks, GPU only),
  `sem-matching-seggpt` (SegGPT paints the region from a few of your masks), `sem-matching-frost` (DINOv3 patches compared by a density ratio), `sem-matching-gfsam` (SAM 2.1 cuts the region at points a graph over DINOv2 matches picks, GPU only) and `sem-matching-matcher` (SAM 2.1 prompted at patches matched one to one with your masks, GPU only, research only), see [segmentation.md](segmentation.md).
- Anomaly: `ano-anomalydino`, `ano-patchcore`, `ano-padim`, `ano-efficientad`, `ano-winclip`, `ano-dinomaly`, `ano-musc` and `ano-embedding`,
  see [anomaly.md](anomaly.md).
- Helper: `int-sam21`, `int-mobilesam` and `int-samhq` (click-to-segment with SAM 2.1, MobileSAM as the fast mode, or SAM-HQ for fine edges, [interactive.md](interactive.md#click-to-segment-int-sam21)).
- Test families that need no PyTorch: `fake-memory`, which embeds with a hash of the bytes, `fake-detect`, which
  predicts boxes around the mean box of each class, and `fake-instance` and `fake-semantic`, which do the same for
  the masks and regions of segmentation.

The plumbing they run on is in section 2: manifests and their validator, the catalogue with a status per
computer, the device probe, one queue lane per device, the worker protocol and runner, the embed job, the workspace
embedding cache, the near-duplicate groups and `continuous-learning bench`
([classification.md](classification.md#backbone-and-embeddings)).

Licence column: code / weights. Continuous Learning is under Apache-2.0; a family with a "research only" licence is
optional, its weights or model code are downloaded only after the person accepts that licence, and the licence is
recorded in every model card. Gated = needs a token kept in the OS keyring and an explicit licence acceptance.

| Functionality | Approach | Family | Licence | CPU | Default | Status |
|---|---|---|---|---|---|---|
| Classification | memory | DINOv2 + automatic head | Apache-2.0 | good | GPU ViT-B/14, CPU ViT-S/14 | available |
| Classification | memory | DINOv3 ViT-S/16 + automatic head | DINOv3 License (custom) | good | ViT-S/16 on every device | available |
| Classification | memory | SigLIP 2 ViT-B/16 + automatic head | Apache-2.0 | slow | ViT-B/16 on every device | available |
| Classification | memory | Perception Encoder Core ViT-T / S / B / L + automatic head | Apache-2.0 | slow | ViT-S/16 on every device | available |
| Classification | memory | BioCLIP ViT-B/16 or BioCLIP 2 ViT-L/14 (biological images only) + automatic head | MIT | slow | ViT-B/16 on CPU, ViT-L/14 on CUDA | available (experimental) |
| Classification | memory | TIPS S/14 or TIPSv2 B/14, L/14 + automatic head | Apache-2.0 | slow | S/14 on CPU, L/14 on CUDA | available (experimental) |
| Classification | memory | ConvNeXt-T / EfficientNet-B0 (timm, ImageNet) + automatic head | Apache-2.0 | good | ConvNeXt-T on every device | available |
| Classification | finetune | EfficientNet-B0 or DINOv2 ViT-S/14, last blocks + linear head (timm) | Apache-2.0 | slow, warned | GPU ViT-S/14, CPU EfficientNet-B0 | available |
| Classification | finetune | DINOv2 ViT-B/14, LoRA or last blocks + linear head | Apache-2.0 | slow, warned | LoRA, rank 8 | available |
| Detection | derived | connected components of the maps of a region version (`det-derived-regions`) | inherits its source | good | every device, experimental | available (experimental) |
| Detection | matching | SAM 2.1 + DINOv2 (No-Time-to-Train style) | Apache-2.0 | batch only | GPU, few boxes | available |
| Detection | matching | OWLv2 B/16 or L/14 image-conditioned, no text (`det-matching-owlv2`) | Apache-2.0 | batch only | GPU, experimental | available (experimental) |
| Detection | finetune | RF-DETR Nano to Large (`det-finetune-rfdetr`) | Apache-2.0 (XL/2XL: PML 1.0, not offered) | Nano, warned | GPU and CPU once there are enough boxes | available (experimental) |
| Detection | finetune | D-FINE Nano to X-Large (`det-finetune-dfine`) | Apache-2.0 (COCO weights only) | Nano, warned | GPU and CPU once there are enough boxes | available (experimental) |
| Detection | finetune | DEIMv2 Atto to N, 0.5 to 3.6 M parameters (`det-finetune-deimv2`) | DEIMv2 License (research only), weights not gated | N, warned | GPU and CPU once there are enough boxes | available (experimental) |
| Segmentation | finetune | U-Net with a ResNet or EfficientNet encoder (`sem-finetune-unet`) | MIT code, Apache-2.0 weights | ResNet-18, warned | GPU and CPU once there are enough masks | available (experimental) |
| Segmentation | finetune | SegFormer B0 to B2, ADE20K weights (`sem-finetune-segformer`) | NVIDIA Source Code License (research only) | B0, warned | GPU and CPU once there are enough masks | available (experimental) |
| Segmentation (objects) | finetune | Mask R-CNN ResNet-50 FPN with new heads (`ins-finetune-maskrcnn`) | BSD-3-Clause code, weights terms not stated [Verify] | slow | GPU and CPU once there are enough objects | available (experimental) |
| Segmentation (objects) | matching | SAM 2.1 + DINOv2 (No-Time-to-Train style; `ins-matching-ntt`) | Apache-2.0 | batch only | GPU, few masks | available |
| Segmentation (objects) | derived | one SAM 2.1 box prompt per box of the current detection version (`ins-derived-boxsam`) | Apache-2.0 plus the licence of the detector | batch only | from 30 instances per class on top of a detector; on CPU as a background job with SAM 2.1 tiny | available |
| Segmentation (objects) | finetune | RF-DETR segmentation head, Seg Nano to Large (`ins-finetune-rfdetr`) | Apache-2.0 | Seg Nano, warned | GPU and CPU once there are enough objects | available (experimental) |
| Anomaly | normal_only | AnomalyDINO (patch k-NN on DINOv2) | Apache-2.0 | good at 448 px | GPU and CPU | available |
| Anomaly | normal_only | PatchCore (patch k-NN on WideResNet-50-2, coreset bank; `ano-patchcore`) | Apache-2.0 (backbone BSD-3-Clause, ImageNet-1k) | good | many Normal images, comparison family | available |
| Anomaly | normal_only | PaDiM (Gaussian per position on ResNet-18 or WideResNet-50-2; `ano-padim`) | Apache-2.0 (WideResNet-50-2: BSD-3-Clause; ImageNet-1k) | good | aligned images, light baseline | available |
| Anomaly | normal_only | EfficientAD S or M (student trained against a frozen teacher, plus an autoencoder; `ano-efficientad`) | Apache-2.0 (teacher distilled from an ImageNet network; Imagenette penalty images) | slow, warned | trained per project, fast per image | available |
| Anomaly | normal_only | WinCLIP (CLIP windows against prompts, optional few-shot bank; `ano-winclip`) | Apache-2.0 (OpenCLIP weights MIT) | good | works with no Normal image, experimental | available (experimental) |
| Anomaly | normal_only | Dinomaly (frozen DINOv2 with registers and a trained decoder; `ano-dinomaly`) | Apache-2.0 | slow, warned | many Normal images, experimental | available (experimental) |
| Anomaly | normal_only | MuSc (each image against the others of the pool, no label; `ano-musc`) | MIT (commercial licence on request from the authors); DINOv2 Apache-2.0 | slow, warned | before any Normal label, experimental | available (experimental) |
| Anomaly | normal_only | the class token of DINOv3 ViT-S/16, nearest Normal image (`ano-embedding`) | DINOv3 License (custom); timm copy, not gated | good | defects of position, experimental | available (experimental) |
| Segmentation | memory | DINOv2 patches + dense head (`sem-memory-dense`) | Apache-2.0 | good at 448 px | ViT-B/14 on GPU, ViT-S/14 on CPU | available |
| Segmentation | matching | DINOv2 patches voted by their nearest labelled patches (`sem-matching-patchknn`) | Apache-2.0 | good at 448 px | ViT-B/14 on GPU, ViT-S/14 on CPU | available |
| Segmentation | matching | DINOv3 ViT-S/16 patches matched to class prototypes, INSID3 style (`sem-matching-insid3`) | Apache-2.0 code, DINOv3 License weights | slow | ViT-S/16 on every device, experimental | available (experimental) |
| Segmentation | matching | SAM 2 with the SANSA adapters: your masks are memory frames (`sem-matching-sansa`) | MIT code and adapters, Apache-2.0 SAM 2 | no (GPU only) | SAM 2 Hiera-L + universal adapters on CUDA, experimental | available (experimental) |
| Segmentation | matching | SegGPT in context: your masks are the prompt (`sem-matching-seggpt`) | Apache-2.0 weights, MIT code | slow | ViT-L/16 on every device | available |
| Segmentation | matching | DINOv3 patches compared with the labelled patches by a density ratio, FROST style (`sem-matching-frost`) | Apache-2.0 code, DINOv3 License weights | slow | ViT-S/16 on CPU, ViT-L/16 on GPU | available |
| Segmentation | matching | SAM 2.1 cuts the region at the points a graph over the DINOv2 matches picks, GF-SAM style (`sem-matching-gfsam`) | MIT code, Apache-2.0 weights | no | Hiera-L + ViT-B/14 on CUDA, experimental | available (experimental) |
| Segmentation | matching | SAM 2.1 prompted at sets of the patches matched one to one with your masks, Matcher style (`sem-matching-matcher`) | BSD-2-Clause code for academic use, Apache-2.0 weights; **research only** | no | Hiera-L + ViT-B/14 on CUDA, experimental | available (experimental) |
| Interactive | none | click-to-segment with SAM 2.1 (`int-sam21`) | Apache-2.0 | good | Hiera-S on GPU, Hiera-T on CPU | available |
| Interactive | none | click-to-segment for fine edges with SAM-HQ (`int-samhq`) | Apache-2.0 code and weights | good | Light HQ-SAM (ViT-Tiny) on CPU, ViT-B on GPU | available (experimental) |
| Interactive | none | click-to-segment in fast mode with MobileSAM (`int-mobilesam`) | Apache-2.0 code, MIT weights | good | TinyViT-5M | available |

Never integrated: DINOv2 XRay-DINO and Cell-DINO weights (medical and microscopy only, left out on purpose), cloud-only detectors (DINO-X, T-Rex2,
Grounding DINO 1.5/1.6: data would leave the machine). Ultralytics YOLO-seg (AGPL-3.0) is
allowed as research only ([segmentation](segmentation.md)); Matcher (academic only) is integrated and recorded as research only
(`sem-matching-matcher`). Families whose licence is unverified (FSOD-VFM, MuSc) stay
out until it is read.

## 2. Family contract

A family is a folder with a **manifest** (static JSON the core can read without torch) and a **worker module** (runs
only inside the ML Python). The core never imports a family's code.

```
src/continuous_learning/ml/
  protocol.py                server side of the JSON-lines protocol: validates every line
  runner.py                  starts a worker, follows its lines, watchdog, cancel, stops the process tree
  devices.py                 device probe of the ML Python (cached), cuda > mps > cpu
  families.py                manifest validator, catalogue, status, parameters
  workers/_protocol.py       JSON-lines protocol on the worker side (the only shared module)
  workers/run.py             single entry: loads the family named in spec.json, calls the operation
  workers/probe.py           devices and installed modules, run in the ML Python
  workers/fake.py            worker of the test family fake-memory (NumPy only)
  workers/fake_detect.py     worker of the test family fake-detect (NumPy only): fit, predict, self_check
  workers/fake_instance.py   worker of the test family fake-instance (NumPy + Pillow): object masks, `instances/`
  workers/fake_semantic.py   worker of the test family fake-semantic (NumPy + Pillow): class probabilities, `regions/`
  workers/_fake_masks.py     what the two fake segmentation workers share: mean box, folders, self_check
  workers/_embedding.py      the embedding loop of the backbone workers (NumPy + Pillow): decode, batches, segments
  workers/backbone.py        worker of the backbone components (torch + timm; ViTs and CNNs): embed, export, self_check
  workers/sam.py             worker of the SAM 2.1 component (the `sam2` package): encode, decode, serve, clicks, masks, self_check
  workers/_sam_clicks.py     clicks to reach an IoU on a reference mask (NumPy + Pillow), for bench
  workers/_sam_masks.py      automatic masks from a grid of points (NumPy + Pillow): filters, suppression, upscale
  workers/det_matching.py    worker of det-matching-ntt (SAM 2.1 + DINOv2 by example, no training): fit, predict, self_check
  workers/_matching.py       matching by example (NumPy): mask pooling, scores against exemplars and negatives, tuning
  workers/derived_regions.py worker of det-derived-regions (runs the region family, boxes from its maps): fit, predict, self_check
  workers/_derived.py        threshold, morphology and connected components of a probability plane (NumPy)
  workers/det_owl.py         worker of det-matching-owlv2 (OWLv2 by example, over det_matching.py): fit, predict, self_check
  workers/_owl.py            its network: OWLv2 of transformers, a box, objectness and class embedding per patch
  workers/det_finetune.py    worker of the det-finetune-* families (the loop, the validation mAP50, the files): fit, predict, export, self_check
  workers/ins_finetune_rfdetr.py  worker of ins-finetune-rfdetr (the same loop on masks, the validation mask mAP50, instances/): fit, predict, export, self_check
  workers/_rfdetr.py         its network: RF-DETR of transformers, pretrained weights, optimiser, queries to boxes
  workers/sem_finetune.py    worker of sem-finetune-unet and sem-finetune-segformer (the loop, tiles, validation mIoU and Dice, the files): fit, predict, export, self_check
  workers/ins_finetune.py    worker of ins-finetune-maskrcnn (the loop, the validation mask AP50, the files): fit, predict, export, self_check
  workers/_ins_export.py     the ONNX export of both instance fine-tunes and its check in ONNX Runtime
  workers/_maskrcnn.py       its network: Mask R-CNN of torchvision, COCO weights, new heads, optimiser, ONNX export
  workers/_unet.py           its network: the U-Net of segmentation_models_pytorch over a timm encoder, optimiser, ONNX export
  workers/_segformer.py      the SegFormer network of transformers: the ADE20K checkpoint with a new class head, optimiser, ONNX export
  workers/_segformer_onnx.py its ONNX wrapper (the logits stretched to the input side, the softmax)
  workers/_seg_engine.py     what the loop needs from a network, and which one runs (U-Net or SegFormer)
  workers/_dfine.py          the D-FINE network, over the RF-DETR one: other classes, input side and backbone rate
  workers/_deimv2.py         the DEIMv2 network, over the RF-DETR engine: the downloaded model code, its loss and weights
  workers/_deimv2_code.py    checks the DEIMv2 code downloaded on demand (pinned commit, SHA-256 per file) and imports it
  workers/finetune.py        worker of the fine-tuning families (torch + timm; LoRA in plain torch): fit, predict, export, self_check
  workers/_cls_views.py      its images: 8-bit pixels decoded once and the random training views (crop, mirrors, jitter)
  workers/_lora.py           its LoRA in plain torch: low-rank updates of the attention layers, folded back after training
  workers/anomalydino.py     worker of ano-anomalydino (torch + timm): Normal patch bank (fit), score maps (predict), self_check
  workers/_anomaly.py        its scoring (NumPy): k-NN merge, top-1% aggregation, foreground mask and when to use it
  workers/dense_regions.py   worker of sem-memory-dense (torch + timm): DINOv2 patch grids, head, regions: fit, predict, self_check
  workers/_dense_head.py     its head (NumPy): patch labels, logistic or MLP head, threshold per class, edge refinement
  workers/patchknn_regions.py  worker of sem-matching-patchknn (torch + timm): the same patch grids, a bank of labelled patches and a k-NN vote
  workers/insid3_regions.py  worker of sem-matching-insid3 (torch + timm): the dense worker with a prototype head on DINOv3 patches
  workers/_patchknn_bank.py  its bank (NumPy): stratified sample, k-NN vote, threshold per class
  workers/sam_matching_regions.py  worker of sem-matching-gfsam and sem-matching-matcher (SAM 2.1 + DINOv2): shots, SAM prompts per class, regions
  workers/_gfsam.py          the GF-SAM method (NumPy): priors, point prompts, the graph of masks, growth and consistency
  workers/_matcher.py        the Matcher method (NumPy): matching both ways, k-means prompts, EMD scores, merge
  workers/_shots.py          the shots of a class (NumPy): a large region first, then the unlike; left out per image
  components.py              component files, variants, extractor fingerprint
  components/<id>.json       a shared network (backbone, segmenter or detector): preprocessing, output, pinned weights
                             per variant; a detector also its architecture (`config`, merged with the variant's)
  weights.py                 consented download, SHA-256 check, cache under the workspace
  weights_states.py          the weights state of every variant, kept until a job ends or the weights folders change
  sam_helper.py              the warm SAM 2.1 workers of click-to-segment: start, decode, idle stop
  embeddings.py              EmbeddingStore: the workspace cache keyed by (image hash, extractor_fp)
  embed.py                   the ml_embed job: weights, missing images, worker, segments, groups
  groups.py                  near-duplicate groups (images alike two by two by cosine)
  heads.py                   prototype, ridge and k-NN heads and the levels (NumPy, runs in the server)
  learn.py                   the learn_and_suggest job: support, head, measure, card, suggestions
  measure.py                 accuracy, macro-F1, recall, precision and F1 per class with a seeded group bootstrap
  models.py                  the immutable model cards, models/m<N>/card.json in the project, and head.npz of memory
  versions.py                current version per type, the answers of each version, the run logs
  promote.py                 make a version current (manual) and write its answers as suggestions
  compare.py                 two versions on the same reference images: paired bootstrap verdict
  anomaly.py                 the anomaly type: threshold auto from the Normal images, levels in words, image AUROC
  advice.py                  when fine-tuning is recommended: examples per class and the last two memory versions
  finetune.py                the ml_train and ml_predict jobs of the fine-tuning families
  split.py                   training / validation split by class and near-duplicate group
  box_data.py                the dataset view of a detection training (dataset.jsonl): support boxes, paths, groups
  box_predictions.py         reads and checks boxes.jsonl; score threshold, NMS per class, at most 100 boxes per image
  box_levels.py              Likely / Uncertain of a suggested box: score threshold calibrated on the validation and held-out support boxes
  detect.py                  the ml_train and ml_predict jobs of the detection families: data, worker, card, measure
  model_export.py            the ml_export_model job: ONNX + model.json in a folder (fine-tuned classifier or detector, memory with its head, regions with a dense head or a fine-tuned U-Net, or fine-tuned objects)
  instance_export.py         the export of the fine-tuned objects (RF-DETR, Mask R-CNN): the choice from the card and model.json
  export_description.py      what model.json says for each kind of exported version
  bench.py                   continuous-learning bench: images/s and peak RAM
  families/<family_id>/
    manifest.json            declaration (section 2.1); its "worker" field points to the module in workers/ that runs it
    README.md                short card: method, sources, licence, limits
```


### 2.1 Manifest

```json
{
  "manifest_version": 1,
  "id": "cls-memory-dinov2",
  "family_version": 1,
  "functionality": "classification",
  "approach": "memory",
  "name": {"pt": "DINOv2 com memória", "en": "DINOv2 memory"},
  "summary": {"pt": "...", "en": "..."},
  "extra": "ml",
  "requires": ["torch", "timm"],
  "components": ["dinov2"],
  "licence": {
    "code": "Apache-2.0", "weights": "Apache-2.0", "kind": "permissive",
    "gated": false, "research_only": false, "source": "https://github.com/facebookresearch/dinov2",
    "verified": true
  },
  "devices": {"cuda": "good", "mps": "good", "cpu": "good"},
  "needs": {
    "data": ["image_classes"],
    "min_per_class": 1,
    "uses_normal_class": false
  },
  "produces": ["class_scores", "novelty"],
  "operations": {
    "embed":   {"where": "worker", "lane": "device"},
    "fit":     {"where": "core",   "lane": "light", "head": "auto"},
    "predict": {"where": "core",   "lane": "light"},
    "export":  {"where": "worker", "lane": "cpu", "formats": ["onnx"]}
  },
  "artefact": "head",
  "variants": [
    {"id": "vits14", "component_variant": "dinov2:vits14", "label": "ViT-S/14", "params_m": 22,
     "default_for": ["cpu"], "ram_mb": [800, 1200]},
    {"id": "vitb14", "component_variant": "dinov2:vitb14", "label": "ViT-B/14", "params_m": 86,
     "default_for": ["cuda", "mps"], "ram_mb": [1300, 2000]}
  ],
  "params": { "...": "section 2.2" },
  "maturity": "proven",
  "worker": "../../workers/backbone.py"
}
```

| Field | Rule |
|---|---|
| `manifest_version` | `1` |
| `id` | `<functionality prefix>-<approach>-<network>`, lower case, stable forever, equal to the folder name. Prefixes: `cls`, `det`, `ins`, `sem`, `ano`, `int`; `fake` is reserved for test families |
| `name`, `summary` | Texts in pt and en carried by the manifest, so a family brings its own texts |
| `family_version` | Integer bumped when the family's behaviour changes for the same parameters (new preprocessing, fixed bug). Part of `config_fp`, so a new version never compares as "the same model" |
| `extra` | The pip extra that installs its dependencies (`ml`, `sam`, `rfdetr`, `dfine`, `deimv2`, `owl`, `anomalib`, `segtrain`, `segformer`, `samhq`); empty when the core install is enough. Families with conflicting pins may name a separate ML Python (section 2.5) |
| `requires` | Import names the probe checks in the ML Python. Missing = "not installed", with the install command shown |
| `components` | Shared networks it uses (by id); their weights and preprocessing live in `components/<id>.json` |
| `licence.kind` | `permissive`, `custom`, `research_only` or `copyleft`. `copyleft` is refused by the manifest validator. `gated: true` needs a recorded licence acceptance and a keyring token |
| `licence.verified` | `false` while RESEARCH.md marks it [Verify]. The UI shows "licence not verified" and the card records it |
| `devices` | `good`, `slow` (offered with a warning), `batch` (only as a background job), `no` (not offered) per device type |
| `needs` | What app data it learns from (section 2.4) and the minimum count to offer it. Below the minimum the family is listed but disabled with the reason |
| `produces` | Prediction types (section 2.3.2). The core decides metrics from the functionality, not from the family |
| `operations` | Which operations exist, where they run (`core` = NumPy in the server, `worker` = subprocess) and on which queue lane |
| `artefact` | What a model version stores: `head` (`head.npz`), `bank` (patch bank `bank.npz`), `references` (exemplar list, no weights), `weights` (fine-tuned checkpoint in `weights/`) |
| `maturity` | `proven`, `practical` or `experimental`, taken from [RESEARCH.md](../RESEARCH.md); `experimental` families are under "More families" in the UI |
| `group` | The family the picker shows the network under: `dino`, `clip`, `distilled`, `cnn`, `domain` or `other` (the closed list `GROUPS` of `ml/catalog/families.py`; a manifest without it is `other`). Its name and its line on when to use it are the texts `ui.models.group.<id>.name` and `.when` |
| `recommended_for` | The device kinds (`cpu`, `mps`, `cuda`) on which this is the recommended network of its functionality; at most one per functionality and device kind, never a research-only or gated one (tested) |
| `provides_scores` | Required in a family that produces `region_probs`: `true` when they are real per-pixel probabilities, `false` for hard masks (the planes are 0 or 1). The core exposes it (`GET /api/families`), so the review shows the threshold slider and the region levels only when it is `true`; `true` is refused in a family that does not produce regions |
| `worker` | The worker module (section 2.3), relative to the family folder, as `../../workers/det_finetune.py` (default `worker.py` in the folder); it must lie inside `ml/`; it imports torch and its own dependencies |

Allowed values: `approach` in `memory`, `matching`, `finetune`, `normal_only`, `derived`, `none`; `needs.data` in
section 2.4; `produces` in section 2.3.2 plus `embeddings`; `operations` keys in `embed`, `fit`, `predict`,
`export`, `encode`, `decode`, `self_check`, each with `where` (`core` or `worker`) and `lane` (`light`, `device`
or `cpu`); `artefact` also `none`; every variant has a unique `id`, a `label` and `default_for` device kinds.

**Component file** (`ml/components/dinov2.json`, validated by `ml/catalog/components.py`): `component_version`, `id`
(equal to the file name), `kind` (`backbone`, `segmenter` and `detector`), `name` (pt and en),
`extra`, `requires`, `worker` (inside `ml/`), `licence`, `preprocessing` (`decode_mode`, `resize`,
`interpolation`, `size`, `sizes`, `multiple_of`, `mean`, `std`), `output` (`token`, `normalise`, `dtype`) and the
variants, each with its timm `model`, `dim`, `batch` per device kind, `default_for` and the pinned **weights**:

```json
{"id": "vits14", "alias": "dinov2-s", "label": "ViT-S/14", "model": "vit_small_patch14_dinov2.lvd142m",
 "dim": 384, "params_m": 22, "default_for": ["cpu"], "batch": {"cpu": 16, "mps": 32, "cuda": 64},
 "weights": {"file": "model.safetensors", "repo": "timm/vit_small_patch14_dinov2.lvd142m",
             "revision": "<40 hex: pinned commit>", "sha256": "<64 hex>", "bytes": 88240510, "licence": "Apache-2.0"}}
```

The weights allow-list is the union of the component catalogues: nothing else is downloaded, and a file of the
list only with the person's consent (`weights_consent_required`, with the size and the licence). A rule test keeps
every in-tree component valid with pinned weights.

A component whose model code is under a licence that does not allow every use (DEIMv2) does not ship that code: its
file has a **code** block (`ml/catalog/code.py`) with the raw address of the repository, the pinned commit, the
licence, `non_commercial` and every file with its SHA-256 and size. The code is downloaded with the weights under
the same consent; for a non-commercial licence the answer adds `non_commercial` and `licence_url`, and the dialog
asks the person to tick a box that accepts the licence (the command line names the licence and its page before
`--download`). The worker checks every hash again before it imports the files, unchanged.

### 2.2 Parameters schema

A subset of JSON Schema that the UI renders as a form and the core validates with its own small validator (no
dependency):

```json
"params": {
  "type": "object",
  "properties": {
    "resolution": {"type": "integer", "enum": [224, 448, 672], "default": 224,
                   "x-label": "param.resolution", "x-help": "param.resolution.help", "x-fingerprint": "extractor"},
    "tiling":     {"type": "boolean", "default": false, "x-label": "param.tiling", "x-fingerprint": "extractor"},
    "head":       {"type": "string", "enum": ["auto", "prototype", "ridge", "knn"], "default": "auto",
                   "x-label": "param.head"},
    "epochs":     {"type": "integer", "minimum": 1, "maximum": 200, "default": 20,
                   "x-default-by-device": {"cpu": 10}, "x-advanced": true}
  }
}
```

| Keyword | Meaning |
|---|---|
| `type`, `enum`, `minimum`, `maximum`, `default` | Standard JSON Schema; only `integer`, `number`, `boolean`, `string` + `enum` are allowed |
| `x-label`, `x-help` | Texts `{"pt": ..., "en": ...}`; `x-label` is required, both languages always |
| `x-default-by-device` | Overrides `default` per device type (`cpu`, `cuda`, `mps`) |
| `x-advanced` | Shown under "Advanced", collapsed |
| `x-fingerprint` | `extractor` when the value changes embeddings (enters `extractor_fp`); otherwise it enters `config_fp` |
| `x-tuned` | The value is chosen by cross-validation on the support when left at `auto`; never on the check set |
| `x-enum-labels` | The text of each `enum` value, `{"<value>": {"pt": ..., "en": ...}}` keyed by the value written as text; one per value. The form shows it in the list, the value alone when there is none |

Every parameter needs a `default` the schema allows; any other keyword is refused. Resolved parameters
(`families.resolve_params`: the values given, checked against the schema, plus the defaults of the device kind)
are written in the job spec and in the model card, so a version is reproducible without the manifest that
created it. An unknown parameter or a value out of range is `family_params_invalid`.

### 2.3 Operations and worker protocol

Every heavy operation is one queued job running `<ml_python> ml/workers/run.py <workspace>/runs/<job>/spec.json`
on the lane of its device. The protocol lines are those of ARCHITECTURE.md section 6 (today `hello`, `progress`,
`log`, `warning`, `segment`, `epoch`, `done`, `error`); `hello`
also reports `family`, `family_version` and the sha256 of the worker file. The spec the server writes today:

```json
{
  "protocol": 1, "job": "j0042", "op": "fit", "family": "det-finetune-rfdetr", "family_version": 1,
  "worker": "<package>/ml/workers/det_finetune.py", "variant": "base",
  "params": {"resolution": 560, "epochs": 30, "lr": 0.0001},
  "device": "cuda:0", "threads": 0, "seed": 1234,
  "inputs": {"dataset": "dataset.jsonl", "classes": ["c001", "c003"], "parent_weights": null},
  "out_dir": "out", "cancel_file": "<workspace>/runs/j0042/cancel"
}
```

The spec of an `embed` job adds `component` (timm model, embedding length, size, preprocessing and the path of
the cached weights file) and `params.batch_size` / `segment_size`; the worker writes segments into `out/` and the
server commits each one to `<workspace>/cache/embeddings/<extractor_fp>/`. Every path is under the workspace or the
package; none is fixed.

| Operation | Input | Output | Who runs it |
|---|---|---|---|
| `embed` | image list + component variant + preprocessing | embedding segments (global or patches) in the shared cache | worker, device lane |
| `fit` | `dataset.jsonl` (section 2.4), parent artefact for warm start | the artefact (`head.npz`, `bank.npz`, `references.json` or `weights/`) | core (memory heads, NumPy) or worker |
| `predict` | image list + artefact | standard prediction files (2.3.2) | core (memory heads) or worker |
| `export` | artefact | `model.onnx` (+ `model.json`), or a reason why the family cannot export | worker, cpu lane |
| `encode` / `decode` | interactive only: image -> cached image embedding; prompt -> mask | `cache/sam/<component>/<variant>/<image id>.<f16|f32>.npz`; mask PNG | worker (`serve` mode for decode) |
| `self_check` | none | contract checks on tiny inputs | worker; used by the probe and tests |

**Evaluation is not a family operation.** The core computes every metric from the standard prediction files with
one NumPy implementation per functionality, so all families are measured the same way (section 3).

Today a worker module defines a class `Family`, built with `Family(spec)`, with one method per operation it
declares; each method takes the protocol `Session` (`progress`, `log`, `warning`, `segment`, `epoch`,
`cancelled`) and
returns the JSON result that goes into `done`. `run.py` writes `hello`, `done` and `error`. The operations are `embed`,
`fit`, `predict` and `export`, as the manifest declares; a family never writes protocol lines itself, it uses
the session.

#### 2.3.1 What the core hands to a worker

Workers never read the project folder. For `fit` and `predict` the core writes a **dataset view** into the job
folder:

```json
{"image_id": "a1b2c3d4e5f60718", "path": "<workspace>/store/a1/a1b2c3d4e5f60718.jpg", "w": 4000, "h": 3000,
 "group": "folder-3", "image_class": "c002",
 "objects": [{"kind": "box", "class": "c003", "bbox": [0.12, 0.30, 0.25, 0.18]},
             {"kind": "mask", "class": "c005", "png": "<project>/masks/a1b2.../o2.png"}],
 "absent": ["c004"], "complete": true}
```

Only support items appear (provenance rule, check set excluded). Geometry is relative; polygons arrive as
polygons and also rasterised when the manifest asks for `masks`.

#### 2.3.2 Standard prediction files

| `produces` | File | Content |
|---|---|---|
| `class_scores` | `scores.npy` + `ids.json` + `classes.json` | float32 (n, C), one row per image, columns in `classes.json` order |
| `novelty` | `novelty.npy` | float32 (n,), k-NN distance to the support ("Don't know") |
| `boxes` | `boxes.jsonl` | one line per image it could read: `{"image_id", "boxes": [{bbox, class, score}]}`, bbox relative `x, y, w, h`, score 0 to 1 |
| `instance_masks` | `instances/<image_id>.npz` | arrays `size` (h, w), `classes` (n strings), `scores` (float32, n), `counts` + `offsets` (the COCO run-lengths of the n masks joined, column-major, background first) |
| `region_probs` | `regions/<image_id>.npz` | arrays `classes` (C strings) and `probs` (float16 (C, h, w) in 0 to 1, at patch or model resolution; the core stretches it to the image with bilinear interpolation and applies a threshold per class) |
| `anomaly_maps` | `anomaly/<image_id>.npy` + `image_scores.npy` | float16 heat map; float32 image score |

The files of masks are `.npz` without pickles, one per image, read one image at a time (`ml/segmentation/mask_predictions.py`): a file for an image that was not asked for, a size that is not the image, a class of another job, a score or probability out of 0 to 1 or runs that do not add up to the pixels stop the job with `worker_protocol`. The core keeps at most 100 masks per image, applies the score threshold and the mask NMS per class of the parameters, and gives each pixel of a region the class of its highest probability among the classes that reach the threshold of the class.

The core checks every file before using it: a line of `boxes.jsonl` that names an image it did not ask for, a
class of another job, a score out of 0 to 1 or a box that is not four finite numbers stops the job with
`worker_protocol`; a box is clamped to the image and dropped when nothing of it is left. It then applies the
score threshold and the non-maximum suppression per class of the parameters (`score_threshold`, `nms_iou`),
whether or not the family did (both change nothing on boxes that already pass them), and keeps at most 100
boxes per image. For the suggestions only, an *Uncertain* box mostly inside a better box of its class is
left out (`drop_contained`). The core turns these into `suggestions` in the label files (kinds `class`, `box`, `mask`, `region`, `anomaly`), the
review queue and the uncertainty levels.

### 2.4 Data each family can use

| `needs.data` | App data | Notes |
|---|---|---|
| `image_classes` | `image_classes` of the label | whole-image class |
| `boxes` | `objects` with `kind: box` | |
| `masks` | `objects` with `kind: mask` or `polygon`; imported masks (`images.json` `masks`) once turned into objects | instance and semantic; with `needs.rasterise: true` the polygons reach the worker as mask PNG files |
| `normal_images` | images whose `image_classes` is the reserved "Normal" class | anomaly |
| `defect_masks` | optional masks on non-normal images | only for evaluation (pixel metrics), never for fitting |
| `none` | nothing | interactive helpers |

A segmentation family reads `dataset.jsonl` with one line per image marked complete: `{image_id, path, w, h, group, objects, absent,
complete}`, each object `{kind: mask, class, png}` (the path of a 1-bit PNG of the size of the image) or `{kind: polygon, class, points, holes}`.
Where objects of two classes overlap the later one wins; negative pixels come only from images marked complete.

States of an image of boxes (one each, first match wins): **To label** (no box, not complete, nothing absent), **No object**
(complete, no box), **Complete** (complete, boxes) and **In progress** (boxes or an absent mark, not complete). The labeled images
of the export are In progress + Complete + No object. Only Complete and No object turn the rest of the image into background: an
image In progress may still miss objects, so it is never read as a negative and detection training (`Labels.box_dataset`)
reads only Complete and No object images.

Negatives: an image marked **complete** for a functionality (every object or region of every class is drawn) makes
the rest of the image a negative; `absent` lists classes known not to be present. Without either, missing objects
are unknown, never negatives (open world, ARCHITECTURE.md 3.2).

### 2.5 Discovery, installation and isolation

1. **Catalogue (core).** At start the core reads the in-tree manifests (`ml/families/*/manifest.json`).
   Reading is JSON only; a rule test fails if the core imports torch, and the workers never import the core.
2. **Availability (ML Python).** `<ml_python> ml/workers/probe.py <module>...` reports the Python, torch, the
   devices and, for each module the families `require`, its installed version. The answer is cached until
   `GET /api/devices?refresh=true`. Each family then gets a **status**: `not_available` (every detected device
   is `no` in its manifest), `needs_extra` (a required module is missing; `missing` lists them and `extra` says
   what to install), `licence_gate` (gated licence not accepted yet) or `installed`, with the usable devices and
   a `recommended_device` (the first `good` one).
3. **Isolation.**
   - One optional extra per family group; the core install has no torch, scikit-learn or opencv.
   - The ML Python is the server's own Python unless `CONTINUOUS_LEARNING_ML_PYTHON` names another one.
   - Workers import only the standard library, NumPy, the heavy ML packages and their neighbours (`_protocol`),
     never `continuous_learning`; `tests/rules/test_workers_isolated.py` checks this by AST.
   - One heavy job per device lane, whatever the family (no family may bypass the queue).

**Adding a family** = a new folder with `manifest.json` (its `worker` field names the module in `ml/workers/`), `README.md` and the contract tests, plus
i18n keys and, if new, an extra in `pyproject.toml`. The registry, queue, verdict, review and UI need no change.
A `memory` classification family on a new backbone is smaller still: a component file (`ml/components/<id>.json`,
weights pinned by commit and SHA-256, the pooling in `output.token`) run by the shared backbone worker, and a
manifest whose first component is that backbone (`cls-memory-siglip2` is one); the job `learn_and_suggest`, the
heads and the levels are shared, and `POST .../learn` takes the family.

### 2.6 Validation and tests

- **Manifest validator** (`families.validate_manifest`, at load): fields and types, id pattern equal to the
  folder name, unique id, known functionality and approach, licence block with `copyleft` refused, devices for
  exactly `cuda`, `mps` and `cpu`, known data, outputs, operations and artefact, unique variants, parameters
  schema restricted to the subset with valid defaults, worker module inside `ml/`. An invalid manifest is listed
  in `damaged` with the field and the reason and never offered; `tests/rules/test_family_manifests.py` keeps every
  in-tree manifest valid. Checking sha256 and pinned revisions comes with the component files.
- **Contract tests** shared by all families of a functionality, run against a tiny random-weight variant (no
  download): `self_check`, output shapes and types of 2.3.2, determinism with a fixed seed (`allclose`), cancel
  between batches, one bad image gives `warning{bad_image}` and does not kill the job, ONNX export round trip when
  declared. Those of detection are in `tests/continuous_learning/ml/detection_contract.py` (the pytest fixture
  `detection_contract`; a family's test calls `check_family("<family_id>", tmp_path, monkeypatch)`): the worker
  module is loaded from the file its manifest names and driven in-process, and its `boxes.jsonl` files are read
  with the core's own reader, so a file the core would refuse fails the test. `fake-detect` passes them. Those of segmentation are in `tests/continuous_learning/ml/mask_contract.py` (fixture
  `mask_contract`): the same checks, with a dataset view of polygons and mask PNG files, and the files read with
  `ml/segmentation/mask_predictions.py`; `fake-instance` and `fake-semantic` pass them.
- Real-weight tests are marked `ml` and opt-in; the fake backbone stays in `tests/`.

## 3. Model versions across families

The registry is family-agnostic: every version is `m<N>` with the same card, states and verdict.

```json
{
  "format_version": 1, "n": 7, "type": "detection", "status": "candidate", "parent": 5,
  "family": {"id": "det-finetune-rfdetr", "version": 1, "approach": "finetune", "variant": "base",
             "worker_sha256": "..."},
  "params": {"resolution": 560, "epochs": 30, "lr": 0.0001},
  "components": [{"id": "rfdetr", "variant": "base", "revision": "<commit>", "sha256": "...",
                  "licence": "Apache-2.0", "licence_verified": true}],
  "artefact": {"kind": "weights", "files": ["weights/model.safetensors"]},
  "extractor_fp": null, "support_fp": "9ab3...", "config_fp": "77c1...", "check_fp": "s4:3f9d...",
  "repro_fp": "c0de...",
  "env": {"package": "...", "python": "3.12.4", "torch": "2.9.0", "device": "cuda:0"},
  "counts": {"classes": 3, "support_images": 80, "instances": 412},
  "metrics": {"snapshot": "s4", "primary": "map50", "value": 0.41, "ci95": [0.33, 0.49], "n_check": 22},
  "timing": {"fit_s": 512.0, "predict_ms_per_image": 38.0, "device": "cuda:0"},
  "licences": ["Apache-2.0"], "research_only": false
}
```

- `config_fp` = hash of family id, `family_version`, variant, resolved parameters, project seed, support policy.
- `current.json` keeps one current version **per functionality**, whatever its family.
- `parent` may point to a version of another family (the timeline is per functionality); warm start
  (`parent_weights`) is only used when parent and child share the family and variant.

### 3.1 Comparing families

Where the evaluation images come from (reference labels, check set, cross-validation) is described in
[evaluation.md](evaluation.md). Families of the same functionality are compared on equal terms:

| Rule | Why |
|---|---|
| Same evaluation snapshot (`check_fp`: reference or check) and same support (`support_fp`) for every candidate in a comparison | Paired test needs the same images |
| Metrics computed by the core from standard prediction files, one implementation per functionality | No family grades itself |
| Primary metric per functionality fixed in advance | No metric shopping |
| Hyper-parameters, head and thresholds tuned only by cross-validation on the support (group k-fold) | The check set stays blind |
| Verdict = paired cluster bootstrap by group (+ exact McNemar for classification), as for any version | One rule for all |
| Every candidate evaluated on a snapshot increments its candidate counter, across families; from 5, "Better" becomes "Better, but many candidates tested" | Trying many families is peeking too |
| Cost columns: fit time, prediction time per image, disk of the artefact | Quality is not the only criterion |
| Licence column with `research_only` and `verified` flags | Visible before promoting |

**Compare** (Evolve area) runs `fit` + `predict` for several family/variant choices on the same snapshot, one job
at a time per device, and shows a table: rows = candidates, columns = primary metric with interval and n, verdict
against current, cost, licence. Nothing is promoted by the comparison; the person promotes one version as usual.

Floors per functionality (from [RESEARCH.md](../RESEARCH.md)): classification at least 10 check images per class; detection 30
to 50 instances per class; segmentation 20 images with masks; anomaly 10 defective and 20 normal. Below them the
comparison shows "Not enough data" for every row.

### 3.2 Continual learning per approach

| Approach | On a new label | On "Save version" | Forgetting control |
|---|---|---|---|
| `memory` | head recomputed from scratch on all cached embeddings (fast); live suggestions | `fit` freezes the head as `m<N>` | none needed: backbone frozen, all data kept |
| `matching` | the reference set (support exemplars and their embeddings) grows; nothing is trained | `references.json` frozen with the exemplar ids | none needed |
| `normal_only` | a new Normal image adds its patches to the bank; threshold recomputed by cross-validation on normal images | `bank.npz` frozen (coreset with a seeded sampler) | none needed |
| `finetune` | nothing (too expensive per label); counter "N new labels since the last version" | weights trained with **full replay** of the support, warm-started from the parent when same family and variant | replay + check set verdict; never automatic |
| `derived` | follows its source | records the source version numbers | inherits |

## 4. Choosing a model in the UI

Learn area, "Model" panel, one list per level:

```
Functionality   Classification  (the annotation type; projects with several types show a tab per type)
Family          ( ) DINOv2 memory            Recommended                   Apache-2.0   needs 1 label/class
                ( ) SigLIP 2 memory                                         Apache-2.0
                ( ) ConvNeXt fine-tune                                      weights [Verify]   needs 50/class (12)
                ( ) DINOv3 memory            Licence to accept              DINOv3 License
                More families v  (experimental)
Size            ( ) ViT-S/14  22 M  88 MB                     ( ) ViT-B/14  86 M  346 MB
Parameters      Resolution [224 v]   Head [Auto v]   Advanced v
                [ Learn from 43 examples and suggest ]
```

- The **recommended** badge follows the rule of the functionality's page (data counts), not a fixed
  choice.
- A family whose `needs` are not met is shown disabled with the reason and the current count.
- "Not installed" families show the extra to install; installing needs the person's or IT's approval and is never
  done by the app.
- Gated families show the licence summary and an acceptance step; the token is stored in the OS keyring.
- The choice is saved per project and functionality as the **active configuration** for live suggestions; every
  version records its own choice in the card.

API: `GET /api/families?functionality=` (the catalogue with status, missing modules, usable devices,
recommended device, parameters schema and, per device kind, the default variant and parameters; damaged
manifests apart) and, per type, `POST .../train`, `GET .../runs`, `GET .../models/{n}`, `POST .../models/{n}/current`, `POST .../predict`,
`GET .../models/compare?a=&b=` and `POST .../models/{n}/export` ([ARCHITECTURE.md](../ARCHITECTURE.md)).

## 5. Devices

The server chooses the device (cuda > mps > cpu) per job when it is queued and records it in the job (`device`), never in the
project configuration (ARCHITECTURE.md 5). `GET /api/devices` lists what the probe found: each CUDA device
(`cuda:N`) with its name and memory, MPS, and the CPU with its threads; without a GPU, or when the ML Python does
not answer, the CPU is always there. Each device is a queue lane, so one heavy job runs per device. Each family declares `good`, `slow`, `batch` or `no`
per device type; a family that is `no` on the CPU is shown with the tag "Requires a GPU" and, when no GPU can be used, the
server refuses to start it (`family_requires_gpu`). Variant defaults come from `default_for`.

A fine-tuning on CUDA caps its memory at what the device has free when it starts (`ml/workers/_memory.py`), so a
batch that does not fit fails at once instead of spilling into system memory, where some drivers let it run many
times slower. The worker then halves `batch_size` for the rest of the training, accumulates the gradients of twice
as many batches where the family accumulates (the images per optimiser step stay the same), repeats the batch and
writes `warning{batch_reduced}` (`batch_size`, `asked`); a batch of one image that does not fit still fails the job.
A batch can also fit only just: the allocator reaches the cap, frees its cache and tries again, many times a step,
and the training runs several times slower until a larger image finally does not fit. After two steps in a row
that needed such a retry (`num_alloc_retries`), the worker halves the batch in the same way, keeps the loss of the
step and repeats nothing; one retry alone changes nothing. The card of the version keeps the warning (`warned`,
[ARCHITECTURE 4.2](../ARCHITECTURE.md#42-model-card-modeljson-immutable-after-creation)), so Runs and Versions show the
batch used next to the one asked, and a training that resumes with a batch it had halved writes the warning again.

Optional accelerators (ONNX Runtime, OpenVINO) run exported models; they are a property of the export, not of the
family.

## 6. Possible future tasks

Image tasks the app does not cover yet. None of them is an annotation type of a project today. Each row says what the
app would need and which networks are candidates, with the licence read in the official repository or model card
(where the official page states no terms, the row says so). "Research only" means the licence bars commercial use, which the
app accepts but records in the card.

| Task | What the app would need | Candidate networks and licences |
|---|---|---|
| Pose and keypoints | A new annotation kind (named points with a skeleton and a visibility flag), an editor on Label, keypoint import and export (COCO keypoints), a measure (OKS-based AP), a detector for the person or object box, and a family contract for point outputs | RTMPose and RTMO in MMPose: Apache-2.0 code [Fact]; the repository page states no terms for the pretrained weights [Fact]. ViTPose (S to H): Apache-2.0 code, weights on OneDrive with no separate licence stated [Fact]; the latest update listed on its page is from 2023 [Fact]. Sapiens (0.3 B to 2 B): CC BY-NC 4.0, research only (recorded, not a reason; the sizes are heavy for a CPU) [Fact]. Ultralytics YOLO-pose is AGPL-3.0 and stays out |
| Oriented (rotated) boxes | A box kind with an angle (`bbox` is axis-aligned today), editing handles that rotate, angle-aware overlap (rotated IoU) in the measure, and export to the DOTA and YOLO-OBB text formats | MMRotate (Oriented R-CNN, RoI Transformer, ReDet, S2A-Net): Apache-2.0, last release 0.3.4 in 2023, a heavy mmcv stack [Fact]. RF-DETR and D-FINE have no oriented variant in their repositories [Fact]. Ultralytics YOLO-OBB is AGPL-3.0 and stays out. The usable path is an axis-aligned detector plus a rotated rectangle fitted to the SAM mask of each box (`ins-derived-boxsam`), with no new network |
| Panoptic segmentation | One output that joins regions (`sem-*`) and objects (`ins-*`) in one mask with an instance id per thing, a panoptic measure (PQ), and a merge rule between the two outputs; the data model already stores both masks and polygons | EoMT (DINOv2 or DINOv3 ViT): MIT code, panoptic, instance and semantic output on one backbone [Fact, repository page]; the checkpoint card of the COCO panoptic Large model lists MIT [Fact]. OneFormer: MIT and ungated; Mask2Former: MIT code with checkpoints tagged `other` on Hugging Face; both older than EoMT [Fact, segmentation.md]. A cheaper first step is a combination of an existing region family and an instance family on the same image |
| Counting | A count per image as a label or as a measure of the detections, a counting measure (MAE and RMSE against reference counts), and exemplar boxes as the prompt; for dense scenes a point annotation | CountGD: MIT code, a 1.2 GB checkpoint on Google Drive, built on Grounding DINO with custom compiled operators, exemplar and text prompts [Fact, README]. CounTR: MIT code, fine-tuned checkpoints on Google Drive [Fact]. For ordinary scenes, counting the boxes of `det-matching-ntt`, `det-finetune-rfdetr` or `det-finetune-dfine` needs no new network |
| OCR | A text annotation kind (a box or polygon with a string), a reading-order and language setting, a measure (character error rate, word accuracy) and an editor for the string | PaddleOCR (PP-OCR detection and recognition, about 2 M parameters for the multilingual recogniser): Apache-2.0, runs on CPU [Fact]. docTR (DBNet, LinkNet, CRNN, PARSeq): Apache-2.0, PyTorch [Fact]. EasyOCR: Apache-2.0 code, and the repository page states no licence for the pretrained models [Fact]. Tesseract: Apache-2.0 code, and the repository page states no licence for the trained language data [Fact]. TrOCR (`microsoft/trocr-base-printed`, about 0.3 B parameters): the model card page read for this audit states no licence |
| Depth estimation | A dense float output with no classes (a depth map per image), a viewer with a colour scale, a measure (AbsRel, delta1 against reference depth), and an annotation of relative or metric depth | Depth Anything V2: code Apache-2.0; Small (24.8 M) Apache-2.0, Base, Large and Giant CC BY-NC 4.0 (allowed here; Base, about 97 M, is a CPU candidate) [Fact]. Depth Anything 3: code Apache-2.0; Small, Base, Metric-Large and Mono-Large Apache-2.0, Large and Giant CC BY-NC 4.0 [Fact]. Depth Pro: the repository licence is an Apple licence that does not mention model weights, and the Hugging Face card lists `apple-amlr`, whose terms were not read [Fact] |
| Similar-image search (retrieval) | An index of the embeddings the app already stores, a query by an image or by a selected region, a result page that opens the images, and a measure (recall at k against reference groups, as for near-duplicates); no new annotation type | No new network: the embeddings of `cls-memory-dinov2`, `cls-memory-dinov3`, `cls-memory-siglip2` and `cls-memory-pe` are the index. faiss: MIT [Fact]; exact search in NumPy is enough for the sizes the app handles, so an index library is optional |
| LLM chat: not recommended | A chat panel that answers questions about the images and the project | Not recommended. Every task already has a faster, purpose-built screen (filters, the measure, the comparison of versions, the suggestions); a local language model is heavy on a CPU, and a cloud one would send the images off the machine. Consistent with the cloud-only detectors in the "never integrated" list |
