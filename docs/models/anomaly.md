# Anomaly and defects

Learns what "normal" looks like from images labelled with the reserved **Normal** class and scores how far each
image and each region is from it. It says "abnormal", not which defect; the defect type comes from a classification
of the abnormal region (`ano-derived-type`). Primary metric: image AUROC (AUPRO at FPR 30%, pixel AUROC and F1 at the
chosen threshold also reported; pixel metrics need defect masks on check images).

## Families

| Family id | Method | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `ano-anomalydino` | k-NN of DINOv2 patches against a bank of normal patches; top-1% aggregation; foreground mask | Apache-2.0 (method repo and DINOv2) [Fact]; own implementation validated against Anomalib | DINOv2 ViT-S/14 (best on simple scenes), ViT-B/14 (complex scenes) | good at 448 / good | 448 or 672 | backbone; bank stays NumPy | proven: MVTec AD 1-shot I-AUROC 96.5 / 96.6 at 448 / 672 [Fact]; ours 94.8 at 448 (below) | learns in the anomaly type |
| `ano-patchcore` | Memory bank of mid-level CNN patches with coreset subsampling | Apache-2.0 (Anomalib) [Fact] | WideResNet-50 [Estimate: about 270 MB] | fair / good | 256 to 320 | yes (Anomalib OpenVINO and ONNX) | proven with many normals (up to 99.6); 83.4 at 1 shot [Fact] | planned (#492) |
| `ano-padim` | Gaussian per patch position | Apache-2.0 (Anomalib) | ResNet-18 / WideResNet-50 | good / good | 256 | yes | practical; needs aligned images | planned (#493) |
| `ano-efficientad` | Student-teacher + autoencoder (trained) | Anomalib Apache-2.0; pretrained teacher weights [Verify] | S, M | slow / good | 256 | yes | practical | planned (#494) |
| `ano-dinomaly` | DINOv2 encoder plus light reconstruction decoder trained on normals; one model for all classes | Apache-2.0 code [Fact]; DINOv2 Apache-2.0 [Fact] | ViT-S, ViT-B, ViT-L | no / good (GPU-only) | 448 | [Verify] | MVTec AD multi-class I-AUROC 99.6 (ViT-B) [Fact] | planned (#467) |
| `ano-supersimplenet` | Fast discriminative detector; also learns from the defect images with masks when they exist | MIT code, Anomalib port Apache-2.0 [Fact]; WRN-50 BSD-3 [Fact] | WideResNet-50 features | unmeasured / good | 256 to 512 | yes (Anomalib exports) [Fact] | practical; only family that uses labelled defects [Estimate] | planned (#468) |
| `ano-musc` | Zero-shot: each image scored against the other unlabeled images of a pool | MIT, commercial licence on request [Fact]; backbone DINOv2 or LAION CLIP | DINOv2 ViT-B/L, CLIP ViT-L | no / good (GPU-only) | 336 to 518 | [Verify] | zero-shot MVTec AD I-AUROC 97.8 [Fact] | planned (#469) |
| `ano-glass` | Normal-only training with synthesised anomalies (gradient ascent in feature space); for weak defects | MIT [Fact]; DTD texture set: `research_only` [Verify] | WideResNet-50 | no / good (GPU-only) | 288 to 384 [Verify] | [Verify] | MVTec AD I-AUROC 99.9 [Fact] | planned (#470) |
| `ano-anomalyclip` | Zero-shot: learned normal and abnormal text prompts on CLIP; no images of the object | MIT code [Fact]; checkpoints trained on MVTec or VisA: `research_only` [Verify] | CLIP ViT-L/14-336 | no / good (GPU-only) | 518 | [Verify] | zero-shot MVTec AD I-AUROC about 91.5 [Estimate] | planned (#471) |
| `ano-winclip` | Zero- and few-shot CLIP with text prompts and window scoring | Anomalib Apache-2.0, port MIT [Fact]; OpenCLIP LAION weights MIT [Fact] | CLIP ViT-B | unmeasured / good | 240 | [Verify] | zero-shot MVTec AD I-AUROC about 91.8 [Estimate]; CPU path to measure | planned (#472) |
| `ano-superadd` | DINOv3 tokens over high-resolution tiles, coreset memory bank, k-NN; for subtle defects (MVTec AD 2) | Anomalib Apache-2.0 [Fact]; DINOv3 timm copies not gated, `custom` licence [Fact] | DINOv3 ViT-S, B, L | no / good (GPU-only) | tiles of 640 | [Verify] | paper results [Verify] | planned (#488) |
| `ano-foundad` | Few-shot manifold projector on a frozen DINOv3 encoder | MIT code [Fact]; DINOv3 timm copies not gated, `custom` licence [Fact] | DINOv3 ViT-S, B, L | no / good (GPU-only) | [Verify] | [Verify] | few-shot, 1 to 4 normals [Fact] | planned (#489) |
| `ano-inpformer` | Intrinsic normal prototypes taken from each test image, ViT encoder-decoder (Dinomaly line) | MIT code [Fact]; DINOv2 Apache-2.0 | ViT-S, B, L [Verify] | no / good (GPU-only) | 448 [Verify] | [Verify] | gain over Dinomaly [Verify] | planned (#490) |
| `ano-adaclip` | Zero-shot: CLIP with hybrid static and dynamic learnable prompts trained on auxiliary industrial and medical sets; the class name is the only input | MIT code [Fact]; weights trained on MVTec AD, VisA and medical sets: `research_only` [Verify] | CLIP ViT-L/14-336; three 42.7 MB weight files, public Hugging Face Space, no login [Fact] | no / good (GPU-only) | [Verify] | [Verify] | zero-shot results on 14 industrial and medical datasets [Fact, README] | planned (#495) |
| `ano-anomalyvfm` | Zero-shot: frozen foundation model (RADIO, DINOv2, CLIP, SigLIP2) with LoRA adapters, trained once on synthetic FLUX images | Code MIT per the Anomalib notice, no licence file upstream [Fact]; weights ungated with no licence stated: `research_only` [Verify] | RADIO about 1.4 GB, DINOv2 about 1.4 GB, CLIP, SigLIP2 [Fact] | no / good (GPU-only) | 672 to 768 | [Verify] | RADIO image AUROC 94.5 averaged over the authors' industrial sets [Fact, README] | planned (#496) |
| `ano-derived-type` | Crop each abnormal region and classify it with the current classification memory | inherits | none | good / good | crops | via sources | composition [Estimate] | planned |

Parameters: `variant`, `resolution` (448 default), `k` (1), `aggregation` (`top1pct`), `foreground_mask` (on),
`coreset_ratio` (PatchCore, 0.1), `threshold` (`auto` = chosen by cross-validation on normal images, never on the
check set).

**Levels, in words** (`ml/anomaly.py`): the threshold decides the side, normal or abnormal; the level has the same
guarantee as in classification and for boxes. The out-of-sample answers are the leave-one-out scores of the Normal
images and the scores of the images labelled with a defect class (never in the bank). **Likely abnormal** starts at
the lowest score above the threshold from which the answers are at least 10 and two bounds reach 0.9:

- the Wilson lower bound (one-sided 95%) of their share of defect images, the rule of classification and boxes;
- the same share at the mix of images expected in use: the share of defect images found beyond the cut (its Wilson
  lower bound) and the share of Normal images flagged there (its Wilson upper bound) are weighted by the share of
  defect images expected among the images to predict, not by the mix of the labelled images. That share is
  estimated from the scores of the images to predict (the share above the threshold, corrected by how many defects
  and Normal images pass it, an adjusted count); with fewer than 10 images to predict, or when the threshold does
  not separate the labelled images, it is the share among the labelled images. The images kept to measure never
  enter it.

The upper bound of the Normal images flagged is what keeps a cut with no wrong answer out of few Normal images from
looking perfect: when defects are rare among the images to predict, Likely abnormal needs many Normal images that
all stay below the cut, and without them it is Uncertain. **Likely normal** is the same rule from the bottom, on
the share of Normal images (`LIKELY_MIN_ANSWERS`, `LIKELY_Z` and `LIKELY_PRECISION` of `heads.py`). The card keeps
the share used (`levels.defect_share`: `value`, and `from` `predicted` or `labelled`) and, per side, the share of
right labelled answers beyond the cut (`precision`) and the weighted bound (`expected`). Without such a score every
answer on that side is Uncertain and Label says about how many more defect or Normal images are missing, as for
boxes; with no image labelled with a defect class nothing is Likely abnormal. Below 5 Normal images there is no
threshold and no suggestion. There is no "Don't know": an image unlike everything is what the type looks for.
The score map is drawn on one scale per version, 0 at the median Normal score `m` and 1 at `t + (t - m)`, clipped,
never stretched per image.

**Leave-one-out by physical part** (`ml/anomaly_learn.py`): the leave-one-out score of a Normal image leaves out
every image of the same physical part, not only the image itself. The part is the import folder when the Normal
images span at least 5 folders and no folder holds half of them, joined with the near-duplicate groups; otherwise the
near-duplicate group; otherwise the image alone. The version card says which rule was used (`bank.left_out`).

**Measured** (the app's own worker, 448 px, ViT-S/14, mask `auto`; seeded splits in halves, by physical part for
KolektorSDD and by image for Magnetic Tile): one half gives the bank (a sample of its Normal images, left out by
part on KolektorSDD, by image on Magnetic Tile) and the labelled defect images the levels are calibrated on; the
other half is the images to predict, whose scores give the expected share of defect images and whose labels give
the share of right answers below. "Labelled mix" is the rule without the weighting.

| Set, split | To predict (Normal / defect) | Image AUROC | Likely abnormal | Likely normal |
|---|---|---|---|---|
| KolektorSDD (KSDD1), seed 0: bank 100 Normal of 25 parts, 26 defect images | 174 / 26 | 99.0 | Uncertain only (`unreachable`) | 163 of 164 (99%) |
| Magnetic Tile, seed 0: bank 150 Normal, 193 defect images | 473 / 199 | 95.1 | 85 of 90 (94%); labelled mix 104 of 117 (89%) | 222 of 223 (100%) |
| KolektorSDD (KSDD1), seed 1: bank 100 Normal of 25 parts, 27 defect images | 175 / 25 | 96.0 | Uncertain only (`unreachable`) | 166 of 172 (97%) |
| Magnetic Tile, seed 1: bank 150 Normal, 186 defect images | 466 / 206 | 92.3 | Uncertain only (`unreachable`); labelled mix 104 of 113 (92%) | 220 of 223 (99%) |

On KolektorSDD the calibrated half has 26 defect images: one-sided 95% needs at least 25 defects beyond the cut
with no wrong answer, and the 100 Normal images cannot rule out that a few percent of new Normal images pass it,
which at the expected mix (about 1 defect for 5 Normal images) is too many; so Likely abnormal is honestly
unreachable there and every abnormal answer is Uncertain. On Magnetic Tile the calibrated half has more than half
defect images while the images to predict have less than a third: weighting by the expected share moves the cut up
and keeps the 90% aim where the labelled mix falls below it (seed 0). On the second split no cut passes both
bounds and Likely abnormal is Uncertain only, although the labelled mix would have held 92% there: the rule gives
up some Likely answers rather than promise a share it cannot back. Likely normal holds the aim on every split.

**Measured** (`tools/eval_anomaly.py`, not shipped): the app's own worker on MVTec AD, 1 Normal image per category
(one seeded draw), 448 px, ViT-S/14, CPU, foreground mask `auto`. Image AUROC (%):

| bottle | cable | capsule | carpet | grid | hazelnut | leather | metal_nut | pill | screw | tile | toothbrush | transistor | wood | zipper | **mean** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 98.0 | 87.3 | 94.4 | 100.0 | 100.0 | 98.3 | 99.9 | 99.6 | 88.7 | 69.5 | 100.0 | 98.3 | 89.1 | 99.4 | 99.1 | **94.8** |

The paper gives 96.5 for the same setting [Fact]. The gap is mostly `screw` (thin object at any angle, a single
Normal image): the paper also adds rotated copies of the Normal images to the bank and masks `screw`, which the
`auto` rule here leaves unmasked [Estimate]. The `auto` mask was used on capsule, hazelnut, pill and toothbrush and
never on the textures.

**Recommended**: GPU `ano-anomalydino` ViT-S/14 at 672 px (ViT-B/14 offered for cluttered scenes); CPU
`ano-anomalydino` ViT-S/14 at 448 px. `ano-patchcore` is the comparison family when there are hundreds of normal
images.

**Continual learning**: each new Normal image adds its patches to the bank; the threshold is recomputed. A defect
image wrongly labelled Normal pollutes the bank, so the review queue shows the most anomalous "normal" images
first.

Hard data: subtle high-resolution defects (MVTec AD 2: state of the art below 60% AU-PRO [Fact]) need tiling or
higher resolution, at a much higher cost.

## Networks not included

Checked and left out (licence and weights read at the source, 2026-12-01). A candidate is out when its weights need an
account, form or payment, when it duplicates a family above, when it gains little over one, or when its licence is
unclear. `PatchCore`, `PaDiM`, `EfficientAD` and `AnomalyDINO` are already in the table above. DINOv3 weights are not a reason to leave a method out: the timm copies download without an account (the licence is custom and is recorded). AnomalyVFM and AdaCLIP were first left out by mistake and are now planned families (#496, #495).

| Network | Source | Reason |
|---|---|---|
| FastFlow, CFlow, UFlow | [Anomalib](https://github.com/open-edge-platform/anomalib) (Apache-2.0 [Fact]) | Normalizing flows: same function as PatchCore and EfficientAD with no measured gain on our data [Verify] |
| RD4AD | [hq-deng/RD4AD](https://github.com/hq-deng/RD4AD) (MIT [Fact]) | Reverse distillation, in Anomalib; superseded by `ano-dinomaly` in multi-class benchmarks [Verify]; last push 2023 [Fact] |
| UniAD | [zhiyuanyou/UniAD](https://github.com/zhiyuanyou/UniAD) (Apache-2.0 [Fact]) | Duplicate of `ano-dinomaly` (unified multi-class); last push 2022 [Fact]; lower scores than Dinomaly [Verify] |
| SimpleNet | [DonaldRR/SimpleNet](https://github.com/DonaldRR/SimpleNet) (MIT [Fact]) | Duplicate of `ano-supersimplenet`, its successor [Fact: Anomalib README]; last push 2024 [Fact] |
| DRAEM | [VitjanZ/DRAEM](https://github.com/VitjanZ/DRAEM) (MIT [Fact]) | Needs the DTD texture set and image-level synthetic training; `ano-glass` covers synthesis; last push 2023 [Fact] |
| UniNet | [pangdatangtt/UniNet](https://github.com/pangdatangtt/UniNet) (MIT [Fact]) | README lists no downloadable checkpoints, only `--load_ckpts` after training [Fact]; would be trained per project and plays the roles of `ano-dinomaly` and `ano-supersimplenet` [Estimate] |
| GeneralAD | [LucStrater/GeneralAD](https://github.com/LucStrater/GeneralAD) (MIT [Fact]) | No pretrained weights listed in the README [Fact]; trains on its own on semantic and near-distribution benchmarks as much as industrial ones [Fact]; last push 2024-12 [Fact] |
| AnomalyGFM | [mala-lab/AnomalyGFM](https://github.com/mala-lab/AnomalyGFM) | Graph anomaly detection (nodes of graph datasets), not images [Fact, README]; GitHub shows no licence file either [Fact]; out of scope for this app |
| InCTRL | [mala-lab/InCTRL](https://github.com/mala-lab/InCTRL) (Apache-2.0 [Fact]) | Few-shot generalist on OpenCLIP, pretrained weights on Google Drive [Fact: README]; same few-shot role as `ano-winclip` and `ano-anomalydino`, no gain shown over them [Estimate] |
| APRIL-GAN | [ByChelsea/VAND-APRIL-GAN](https://github.com/ByChelsea/VAND-APRIL-GAN) (MIT [Fact]) | Zero-shot CLIP method of the same class as `ano-winclip` and `ano-anomalyclip`; 2023 challenge entry, last push 2025-08 [Fact]; no gain over `ano-anomalyclip` expected [Estimate] |
| MambaAD | [lewandofskee/MambaAD](https://github.com/lewandofskee/MambaAD) | The repository exists [Fact]. GitHub shows no licence file (the weights on Hugging Face are Apache-2.0, ungated, one file per benchmark) [Fact]; it needs `mamba_ssm`, `triton` and `causal_conv1d` CUDA kernels [Fact, README]; same multi-class reconstruction role as `ano-dinomaly`, with MVTec AD image AUROC 98.6 against 99.6 [Fact, both READMEs] |

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).

### Comparing two versions

Compare (`ml/compare_anomaly.py`) works on the images kept to measure that both versions scored: each version
keeps the score of every such image (`reference_scores.json`, never shown). The difference is the image AUROC
of B minus that of A, with a paired group bootstrap (images of one group are drawn together, 1000 resamples,
fixed seed), and the verdict follows the rule of every type ([evaluation.md](evaluation.md#24-comparing-two-versions)):
better, no clear difference, worse, or not enough data. Not enough data also comes when the Normal side or the
defect side has fewer than 10 images. The answer lists both sides with their images and groups. A version made
before the scores were kept cannot be compared (`answers_not_kept`).

### Learning again on its own

The setting "Learn again on its own" works as in classification: off by default, it learns again after every N
new examples, waits for any learning of the type, pauses while an older version is kept current and never
changes a label. An example is an image labeled Normal or with a defect class (unit: images). It starts once
5 images are labeled Normal (below that there is no threshold, so no suggestion) and after a first version made
with Learn. The learning uses the family, variant and parameters of the newest version, never downloads weights
(it pauses until they are there) and needs no embedding. Runs shows it with the origin "Auto".

### Most useful first

`ml/anomaly_order.py` ranks the images nobody labelled by how close their score is to the threshold, in units of
the distance between the threshold and the median Normal score (reason `unsure`); an image whose global embedding
is farther from every labelled Normal image than the Normal images are from each other comes first (`looks_new`,
from 5 Normal images); the ranking is mixed in blocks with farthest-first variety on the global embeddings
(`variety`, `ml/ranking.py`). Without a threshold the order is variety only. The images kept to measure never
enter it.

The order is **off**: a version of the anomaly type keeps no order (`WRITES_ORDER` in `ml/anomaly_learn.py`), so
the useful sort shows the default order. The offline replay `tools/eval_ano_order.py` labels rounds of 10
images up to 100 with four orders (random, unsure, farthest first, the mix), 5 seeds, and measures the image
AUROC on 50 images per set kept apart. The goal was at least 15% fewer labels than random order to reach the
AUROC random reaches with 50 labels, on 2 of 3 public sets. On KolektorSDD (399 images, 50 groups) and
Magnetic Tile (1344 images) neither the unsure order nor the mix reached it; MVTec AD, the third set, was not
available, so the goal could not be met. Labelling near the threshold finds more defect images per round,
but it does not make the bank or the threshold better sooner than random order.

### Rejections

A rejection is about the side of one image, kept in `rejected_suggestions` as in classification. Rejecting an
abnormal suggestion says "not abnormal here": every defect class counts as rejected on that image
(`review.side_rejections`), so the next version suggests Normal there, at most Uncertain, even when it would
name another defect class. Rejecting Normal says "not Normal here": the next version suggests its defect class,
at most Uncertain. With both sides rejected the image is "Don't know". The id of an image is the hash of its
bytes, so a rejection holds while the image is unchanged.

A rejection is never an example: the bank is built only from the images a person labelled Normal, and the
measure reads the scores of the images kept to measure, never the suggestions. The card counts the suggested
images that have a rejection in `rejections`. Info > Rejected lists the rejections of the image with Forget,
and the next version offers the side again.

The 409 `suggestion_changed` guard of classification holds: an answer to a suggestion a newer version replaced
writes nothing.

The offline replay `tools/eval_ano_rejections.py` checks this with the app's own scoring, threshold, levels,
suggestion and mask. Per seed it labels 50 random images (version 1), rejects 10 or 30 suggestions whose side is
wrong (with noise 0.2, a fifth of the rejections hit a right side instead), labels 10 more images (version 2)
and compares the mask with a variant that also adds each rejected "abnormal" to the bank. 5 seeds, image AUROC
on a group-aware reference kept apart. Rule fixed before running: the mask holds when no rejected image is shown
on the rejected side again and none is Likely; the bank variant is used only if its AUROC is never lower and
higher on most sets.

| Data | Rejections | Noise | Flagged again without the mask | Flagged again with the mask | Right side shown | Likely shown | AUROC, mask | AUROC, rejected in the bank |
|---|---|---|---|---|---|---|---|---|
| KolektorSDD | 10 | 0.0 | 0.820 (41/50) | 0.000 (0/50) | 1.000 (50/50) | 0 | 0.959 | 0.950 (-0.010) |
| KolektorSDD | 10 | 0.2 | 0.820 (41/50) | 0.000 (0/50) | 0.800 (40/50) | 0 | 0.959 | 0.953 (-0.007) |
| KolektorSDD | 30 | 0.0 | 0.777 (73/94) | 0.000 (0/94) | 1.000 (94/94) | 0 | 0.959 | 0.951 (-0.009) |
| KolektorSDD | 30 | 0.2 | 0.820 (100/122) | 0.000 (0/122) | 0.754 (92/122) | 0 | 0.959 | 0.934 (-0.025) |
| Magnetic Tile | 10 | 0.0 | 0.940 (47/50) | 0.000 (0/50) | 1.000 (50/50) | 0 | 0.882 | 0.884 (+0.002) |
| Magnetic Tile | 10 | 0.2 | 0.920 (46/50) | 0.000 (0/50) | 0.800 (40/50) | 0 | 0.882 | 0.882 (+0.000) |
| Magnetic Tile | 30 | 0.0 | 0.953 (143/150) | 0.000 (0/150) | 1.000 (150/150) | 0 | 0.882 | 0.889 (+0.007) |
| Magnetic Tile | 30 | 0.2 | 0.947 (142/150) | 0.000 (0/150) | 0.800 (120/150) | 0 | 0.882 | 0.874 (-0.008) |

Without the mask, most rejected images (78% to 95%) would be flagged on the same side again; with it none is,
and none is Likely. With wrong rejections the shown side follows the reviewer, so the error stays visible as
Uncertain and Info > Rejected can undo it. Adding the rejected images to the bank lowers the AUROC on
KolektorSDD in every setting and changes it by less than 0.01 on Magnetic Tile, so a rejection stays out of the
bank. On KolektorSDD fewer than 30 wrong suggestions were left in some seeds, hence n below 150.
