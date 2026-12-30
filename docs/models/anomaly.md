# Anomaly and defects

Learns what "normal" looks like from images labelled with the reserved **Normal** class and scores how far each
image and each region is from it. It says "abnormal", not which defect; the defect type comes from a classification
of the abnormal region (`ano-derived-type`). Primary metric: image AUROC (AUPRO at FPR 30%, pixel AUROC and F1 at the
chosen threshold also reported; pixel metrics need defect masks on check images).

## Families

| Family id | Method | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `ano-anomalydino` | k-NN of DINOv2 patches against a bank of normal patches; top-1% aggregation; foreground mask | Apache-2.0 (method repo and DINOv2) [Fact]; own implementation validated against Anomalib | DINOv2 ViT-S/14 (best on simple scenes), ViT-B/14 (complex scenes) | good at 448 / good | 448 or 672 | no | proven: MVTec AD 1-shot I-AUROC 96.5 / 96.6 at 448 / 672 [Fact]; ours 94.8 at 448 (below) | available |
| `ano-patchcore` | k-NN of WideResNet-50-2 patches (layers 2 and 3) against a greedy coreset of the Normal patches; Euclidean distance; image score is the largest patch score | Apache-2.0 (Anomalib and [patchcore-inspection](https://github.com/amazon-science/patchcore-inspection)) [Fact]; own implementation validated against Anomalib; backbone BSD-3-Clause, trained on ImageNet-1k, whose data terms are research oriented, so the weights are research and non-commercial use [Verify] | WideResNet-50-2 (`wrn50`, timm `wide_resnet50_2.tv_in1k`, 276 MB, pinned commit and SHA-256) | good / good | 224, 256 (default) or 320 | no | practical: MVTec AD I-AUROC up to 99.6 with many normals, 83.4 at 1 shot [Fact: AnomalyDINO Tab. 2] | available |
| `ano-padim` | One Gaussian (mean and covariance) per position of the patch grid on ResNet features of layers 1 to 3; Mahalanobis distance; image score is the largest patch score | Apache-2.0 (Anomalib) [Fact]; own implementation validated against Anomalib; backbones Apache-2.0 (ResNet-18) and BSD-3-Clause (WideResNet-50-2), trained on ImageNet-1k, whose data terms are research oriented, so the weights are research and non-commercial use [Verify] | ResNet-18 (`resnet18`, component variant `r18`, timm `resnet18.a1_in1k`, 47 MB), WideResNet-50-2 (`wrn50`, 276 MB), pinned commits and SHA-256 | good / good | 224 or 256 (default) | no | practical: needs aligned images (same pose and framing) [Fact: docs table]; weaker on non-aligned objects [Estimate] | available |
| `ano-efficientad` | A student network is trained per project to reproduce a frozen teacher (a patch description network) on the Normal images, plus an autoencoder for logical anomalies; the map is where the student disagrees with the teacher or the autoencoder; image score is the largest value | Apache-2.0 (Anomalib and the [EfficientAD repository](https://github.com/nelson1425/EfficientAD)) [Fact]; own implementation validated against Anomalib; teacher weights Apache-2.0 (Anomalib release asset, distilled from a network trained on ImageNet, whose data terms are research oriented, so the weights are research and non-commercial use [Verify]); penalty images from Imagenette (Apache-2.0, a subset of ImageNet) | EfficientAD-S (`small`, default) and EfficientAD-M (`medium`), 40 MB zip of teachers and 99 MB Imagenette archive, both pinned by SHA-256 | slow, warned / good | 256 | no | practical: very fast per image in the paper's GPU setting [Fact: claim of the paper] | available |
| `ano-winclip` | CLIP compares windows of the image (2 x 2 and 3 x 3 patches) with sentences that describe the normal and the defective object (zero-shot) and, when there are Normal images, with their windows (1, 2 or 4 shots); harmonic mean per patch; image score from the whole image, averaged with the largest few-shot patch when there are shots | Apache-2.0 (Anomalib `winclip`) [Fact]; port [caoyunkang/WinClip](https://github.com/caoyunkang/WinClip) MIT [Fact]; own implementation | OpenCLIP ViT-B/16 (LAION-2B), `open_clip_model.safetensors`, 598 MB, MIT, not gated, pinned commit and SHA-256 | good / good | 224 | no | experimental: zero-shot MVTec AD image AUROC about 91.8 [Estimate: from memory of the paper; verify]; weaker than AnomalyCLIP | available |
| `ano-dinomaly` | A frozen DINOv2 encoder with registers and a decoder trained per project to rebuild the tokens of eight of its blocks; the map is one minus the cosine between encoder and decoder tokens; image score is the largest value | Apache-2.0 (the [Dinomaly repository](https://github.com/guojiajeremy/Dinomaly), which asks for an acknowledgement in derived work, and Anomalib) [Fact]; own implementation, with plain attention in the decoder; DINOv2 weights Apache-2.0 | DINOv2 ViT-S/14 (default on CPU) or ViT-B/14 with registers, timm, pinned commits and SHA-256 | slow, warned / good | 224 (default) or 448 | no | experimental: MVTec AD multi-class image AUROC 99.6 with ViT-B [Fact: repository] | available (experimental) |
| `ano-musc` | Each image is scored against the other images of a pool with no label: a patch is compared with its nearest patch in every other image and takes the mean of the smallest distances; features of four middle DINOv2 blocks; image score is the mean of the top 1% patches | MIT (MuSc and MuSc-V2 repositories) [Fact]; the authors offer a commercial licence on request [Fact: README], so the licence chip reads custom and project use is non-commercial; own implementation; DINOv2 weights Apache-2.0 | DINOv2 ViT-S/14 (default on CPU) or ViT-B/14, the weights of the `dinov2` component | slow, warned / good | 224 (default) or 448 | no | experimental: zero-shot MVTec AD image AUROC 97.8 with CLIP ViT-L/14-336 at 518 px [Fact: README]; ours uses DINOv2 [Estimate: lower] | available (experimental) |
| `ano-embedding` | The class token of DINOv3 describes the whole image as one vector; an image is scored by its cosine distance to the nearest Normal image (the `k` nearest); the map is one cell; no foreground mask | DINOv3 License (custom, recorded in the card); weights from the ungated timm copy [Fact]; own implementation of the image-level rule of AnomalyDINO on the class token | DINOv3 ViT-S/16 (22 M parameters) at 224 or 448 px | good / good | 224 or 448 px | no: a version is its bank | experimental | available (experimental) |

Parameters: `variant`, `resolution` (448 default; `ano-patchcore`: 256), `k` (1), `aggregation` (`top1pct`),
`foreground_mask` (on), `features` (`ano-padim`, 100), `coreset_ratio` (`ano-patchcore`, 0.1; a coreset keeps at least 1024 rows), `threshold` (`auto` = chosen by cross-validation on normal images, never on the
check set).

**Levels, in words** (`ml/anomaly/anomaly.py`): the threshold decides the side, normal or abnormal; the level has the same
guarantee as in classification and for boxes. The out-of-sample answers are the leave-one-out scores of the Normal
images, the scores of the images labelled with a defect class and the scores of the images kept to measure, on the
side of their reference class (none of them is in the bank; the threshold `auto` stays on the Normal examples alone).
The images kept to measure count because a folder imported with its classes keeps most of its images, and every
defect image, to measure: the examples alone could never make an answer Likely. As for several classes per image,
the share of right Likely answers that Evaluate then shows on them is partly measured on the images the levels were
chosen on. The card counts them (`levels.measured`). **Likely abnormal** starts at
the lowest score above the threshold from which the answers are at least 10 and two bounds reach 0.9:

- the Wilson lower bound (one-sided 95%) of their share of defect images, the rule of classification and boxes;
- the same share at the mix of images expected in use: the share of defect images found beyond the cut (its Wilson
  lower bound) and the share of Normal images flagged there (its Wilson upper bound) are weighted by the share of
  defect images expected among the images to predict, not by the mix of the labelled images. That share is
  estimated from the scores of the images to predict (the share above the threshold, corrected by how many defects
  and Normal images pass it, an adjusted count); with fewer than 10 images to predict, or when the threshold does
  not separate the labelled images, it is the share among the labelled images and the images kept to measure.

The upper bound of the Normal images flagged is what keeps a cut with no wrong answer out of few Normal images from
looking perfect: when defects are rare among the images to predict, Likely abnormal needs many Normal images that
all stay below the cut, and without them it is Uncertain. **Likely normal** is the same rule from the bottom, on
the share of Normal images (`LIKELY_MIN_ANSWERS`, `LIKELY_Z` and `LIKELY_PRECISION` of `heads.py`). The card keeps
the share used (`levels.defect_share`: `value`, and `from` `predicted` or `labelled`) and, per side, the share of
right labelled answers beyond the cut (`precision`) and the weighted bound (`expected`). Without such a score every
answer on that side is Uncertain and Label says about how many more defect or Normal images are missing, as for
boxes; with no image labelled with a defect class nothing is Likely abnormal. Below 5 Normal images there is no
threshold and no suggestion. There is no "Don't know": an image unlike everything is what the type looks for.

**Threshold chosen by a goal** (`ml/anomaly/threshold_choice.py`): Evaluate leads with what the threshold of a
version catches on the images kept to measure (the defect images found and the Normal images flagged, each with its
95% Wilson interval); the image AUROC says how well the scores rank the images at any threshold and sits in the
details. A person can choose the threshold by what matters more: catch at least N% of the defect images, or flag at
most N% of the Normal images. The preview reads the scores the version kept (`reference_scores.json`), so no model
runs: the highest threshold that meets the goal on the images kept to measure, with what it finds and flags there.
Below 10 images on either side there is no preview. "Use this threshold" keeps the goal with the version
(`models/m<n>/threshold.json`, read with the card as `threshold_choice`); it never makes a version current and the
version keeps its answers. The next anomaly version turns the goal chosen last into its own threshold on its own
images kept to measure. Counting its shares on the same images would be optimistic, so they are cross-fitted
(`ml/measure/crossfit.py`): the images kept to measure are split in 5 parts, whole physical parts together, and
each part is counted with the threshold the goal gives on the other four (`at_threshold.counted` `cross_fitted`).
A Likely level that came from a target share right is counted the same way (`likely_level.cross_fitted`); when
that gives fewer than 10 Likely answers, the version keeps its own level (`reason` `unreachable_apart`). The
version keeps what it used in its card as `threshold_level` (`source` `target`, or `own` with `reason`
`not_enough_data` below the floor). When a version finds fewer than half of the defect images at
its threshold, the next step of Evaluate says so and suggests more Normal examples, a larger size or a goal.
The score map is drawn on one scale per version, 0 at the median Normal score `m` and 1 at `t + (t - m)`, clipped,
never stretched per image.

**Leave-one-out by physical part** (`ml/anomaly/learn.py`): the leave-one-out score of a Normal image leaves out
every image of the same physical part, not only the image itself. The part is the import folder when the Normal
images span at least 5 folders and no folder holds half of them, joined with the near-duplicate groups; otherwise the
near-duplicate group; otherwise the image alone. The version card says which rule was used (`bank.left_out`). The measure of the image AUROC and Compare resample
the images kept to measure by the same physical part. A perfect separation gives an AUROC of 1 in every draw; its
interval is then the Wilson interval of 1 on the parts of the smaller side (Normal or defect), as in
[evaluation.md](evaluation.md#23-what-is-measured-now) [Estimate: the AUROC is not a share of parts].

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

**Measured** (`tools/eval/anomaly/measure.py`, not shipped): the app's own worker on MVTec AD, 1 Normal image per category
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

**Coverage.** The app uses seven methods: PatchCore, PaDiM, EfficientAD, AnomalyDINO, WinCLIP, Dinomaly and MuSc, covering memory banks, reconstruction, zero-shot CLIP and unlabelled scoring. Every other strong candidate is either a variant of one of those roles (normalizing flows, distillation, synthetic-defect and CLIP adapters), has no released weights or licence, or needs CUDA-only kernels. One is watched: Dinomaly2, the successor of Dinomaly, whose public code is still a preview.

Checked and left out (licence and weights read at the source, 2026-12-01). A candidate is out when its weights need an
account, form or payment, when it duplicates a family above, when it gains little over one, or when its licence is
unclear. `PatchCore`, `PaDiM`, `EfficientAD` and `AnomalyDINO` are already in the table above. DINOv3 weights are not a reason to leave a method out: the timm copies download without an account (the licence is custom and is recorded).

| Network | Source | Reason |
|---|---|---|
| FastFlow, CFlow, UFlow | [Anomalib](https://github.com/open-edge-platform/anomalib) (Apache-2.0 [Fact]) | Normalizing flows: same function as PatchCore and EfficientAD with no measured gain on our data [Verify] |
| RD4AD | [hq-deng/RD4AD](https://github.com/hq-deng/RD4AD) (MIT [Fact]) | Reverse distillation, in Anomalib; superseded by `ano-dinomaly` in multi-class benchmarks [Verify]; last push 2023 [Fact] |
| UniAD | [zhiyuanyou/UniAD](https://github.com/zhiyuanyou/UniAD) (Apache-2.0 [Fact]) | Duplicate of `ano-dinomaly` (unified multi-class); last push 2022 [Fact]; lower scores than Dinomaly [Verify] |
| SimpleNet | [DonaldRR/SimpleNet](https://github.com/DonaldRR/SimpleNet) (MIT [Fact]) | Same feature-space role as `ano-patchcore` and `ano-efficientad`; its successor SuperSimpleNet is in the group row below [Fact: Anomalib README]; last push 2024 [Fact] |
| DRAEM | [VitjanZ/DRAEM](https://github.com/VitjanZ/DRAEM) (MIT [Fact]) | Needs the DTD texture set and image-level synthetic training; synthesis-based methods such as GLASS are in the group row below; last push 2023 [Fact] |
| UniNet | [pangdatangtt/UniNet](https://github.com/pangdatangtt/UniNet) (MIT [Fact]) | README lists no downloadable checkpoints, only `--load_ckpts` after training [Fact]; would be trained per project and plays the role of `ano-dinomaly` [Estimate] |
| GeneralAD | [LucStrater/GeneralAD](https://github.com/LucStrater/GeneralAD) (MIT [Fact]) | No pretrained weights listed in the README [Fact]; trains on its own on semantic and near-distribution benchmarks as much as industrial ones [Fact]; last push 2024-12 [Fact] |
| AnomalyGFM | [mala-lab/AnomalyGFM](https://github.com/mala-lab/AnomalyGFM) | Graph anomaly detection (nodes of graph datasets), not images [Fact, README]; GitHub shows no licence file either [Fact]; out of scope for this app |
| InCTRL | [mala-lab/InCTRL](https://github.com/mala-lab/InCTRL) (Apache-2.0 [Fact]) | Few-shot generalist on OpenCLIP, pretrained weights on Google Drive [Fact: README]; same few-shot role as `ano-winclip` and `ano-anomalydino`, no gain shown over them [Estimate] |
| APRIL-GAN | [ByChelsea/VAND-APRIL-GAN](https://github.com/ByChelsea/VAND-APRIL-GAN) (MIT [Fact]) | Zero-shot CLIP method of the same class as `ano-winclip`; 2023 challenge entry, last push 2025-08 [Fact]; no gain over `ano-winclip` expected [Estimate] |
| MambaAD | [lewandofskee/MambaAD](https://github.com/lewandofskee/MambaAD) | The repository exists [Fact]. GitHub shows no licence file (the weights on Hugging Face are Apache-2.0, ungated, one file per benchmark) [Fact]; it needs `mamba_ssm`, `triton` and `causal_conv1d` CUDA kernels [Fact, README]; same multi-class reconstruction role as `ano-dinomaly`, with MVTec AD image AUROC 98.6 against 99.6 [Fact, both READMEs] |
| Dinomaly2 | [guojiajeremy/Dinomaly2](https://github.com/guojiajeremy/Dinomaly2) (Apache-2.0 [Fact, README]) | Successor of `ano-dinomaly`; the paper reports 99.9 image AUROC on MVTec AD in the unified setting [Fact, arXiv 2510.17611]. The repository is a preview whose README warns of bugs and configs that differ from the paper, and lists no checkpoints [Fact]. Watched: it replaces `ano-dinomaly` once a stable release exists |
| SuperSimpleNet | [blaz-r/SuperSimpleNet](https://github.com/blaz-r/SuperSimpleNet) | MIT code [Fact]; checkpoints on Hugging Face and Google Drive with no weights licence stated [Fact]. Same role as `ano-patchcore` and `ano-efficientad` (a light supervised head on frozen features); no gain shown over them for this app [Estimate] |
| GLASS | [cqylunlun/GLASS](https://github.com/cqylunlun/GLASS) | MIT code and dataset [Fact]; only GLASS-j weights for MVTec AD, on Google Drive, with no weights licence stated [Fact]; needs the DTD texture set. Synthesis-based, so it overlaps `ano-efficientad` and `ano-dinomaly` [Estimate] |
| AnomalyCLIP | [zqhang/AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) | MIT code [Fact]; the README has a checkpoints folder but names no weights licence [Fact]. Zero-shot CLIP method of the class of `ano-winclip` [Estimate] |
| AdaCLIP | [caoyunkang/AdaCLIP](https://github.com/caoyunkang/AdaCLIP) | MIT code [Fact]; weights on Google Drive, Baidu Drive and a Hugging Face demo with no weights licence stated [Fact]. Zero-shot CLIP method of the class of `ano-winclip` [Estimate] |
| INP-Former | [luow23/INP-Former](https://github.com/luow23/INP-Former) | MIT code [Fact]; weights on Google Drive with no weights licence stated; builds on Dinomaly, so it overlaps `ano-dinomaly`; its Real-IAD data needs a request to the authors [Fact] |
| AnomalyVFM, SuperADD, FoundAD | none located | No repository was found at the path tried for AnomalyVFM (404), and none was located for SuperADD and FoundAD in this audit, so there is no licence to cite and nothing to download [Fact]. Their role overlaps `ano-anomalydino` and `ano-musc` [Estimate] |

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).

### Comparing two versions

Compare (`ml/anomaly/compare_anomaly.py`) works on the images kept to measure that both versions scored, without the
near-copies of an example of either version ([evaluation.md](evaluation.md#4-leakage-rules)): each version
keeps the score of every such image (`reference_scores.json`, never shown). The difference is the image AUROC
of B minus that of A, with a paired group bootstrap (the images of one physical part, as in the leave-one-out above, are drawn together,
1000 resamples, fixed seed), and the verdict follows the rule of every type ([evaluation.md](evaluation.md#24-comparing-two-versions)):
better, no clear difference, worse, or not enough data. Not enough data also comes when the Normal side or the
defect side has fewer than 10 images. The answer lists both sides with their images and parts. A version made
before the scores were kept cannot be compared (`answers_not_kept`).

### Learning again on its own

The setting "Learn again on its own" works as in classification: off by default, it learns again after every N
new examples, waits for any learning of the type, pauses while an older version is kept current and never
changes a label. An example is an image labeled Normal or with a defect class (unit: images). It starts once
5 images are labeled Normal (below that there is no threshold, so no suggestion) and after a first version made
with Learn. The learning uses the family, variant and parameters of the newest version, never downloads weights
(it pauses until they are there) and needs no embedding. Runs shows it with the origin "Auto".

### Most useful first

`ml/anomaly/order.py` ranks the images nobody labelled by how close their score is to the threshold, in units of
the distance between the threshold and the median Normal score (reason `unsure`); an image whose global embedding
is farther from every labelled Normal image than the Normal images are from each other comes first (`looks_new`,
from 5 Normal images); the ranking is mixed in blocks with farthest-first variety on the global embeddings
(`variety`, `ml/embeddings/ranking.py`). Without a threshold the order is variety only. The images kept to measure never
enter it.

The order is **off**: a version of the anomaly type keeps no order (`WRITES_ORDER` in `ml/anomaly/learn.py`), so
the useful sort shows the default order. The offline replay `tools/eval/anomaly/order.py` labels rounds of 10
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

The offline replay `tools/eval/anomaly/rejections.py` checks this with the app's own scoring, threshold, levels,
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

## Measured through the application (#1084)

VisA `candle` (public, used instead of MVTec AD), 1,100 images, two classes (Normal, Defect): 10 normal images labelled to learn and 1,090 kept as reference (990 normal, 100 with a defect). Each family ran with its default parameters; the measure is the one the version card shows (image AUROC with its 95 % bootstrap interval over 1,090 images, 1,000 resamples), plus the share of defects found and of normal images flagged at the threshold the version sets for itself.

| Family | Variant | AUROC (95 % interval) | Defects found at its threshold | Normal images flagged |
|---|---|---|---|---|
| `ano-patchcore` | WRN-50, 256 px | 0.911 (0.884-0.934) | 48 % (38-58) | 4.3 % (3.2-5.8) |
| `ano-anomalydino` | ViT-S/14, 672 px | 0.893 (0.860-0.923) | 69 % (59-77) | 9.6 % (7.9-11.6) |
| `ano-dinomaly` | ViT-B/14, 1,500 steps | 0.840 (0.803-0.875) | 53 % (43-62) | 11.6 % (9.8-13.8) |
| `ano-padim` | ResNet-18, 256 px | 0.816 (0.778-0.850) | 15 % (9-23) | 1.9 % (1.2-3.0) |
| `ano-musc` | ViT-B/14, 224 px | 0.815 (0.776-0.855) | 24 % (17-33) | 3.6 % (2.6-5.0) |
| `ano-winclip` | ViT-B/16, 4 shots | 0.735 (0.688-0.782) | 12 % (7-20) | 1.6 % (1.0-2.6) |
| `ano-efficientad` | small, 2,000 steps | 0.709 (0.663-0.750) | 54 % (44-63) | 27.1 % (24.4-29.9) |

Results and problems met: https://github.com/karemdm/continuous-learning/issues/1136. With only 10 normal images PatchCore ranks best (0.911) and AnomalyDINO is close (intervals overlap). The threshold each version sets from its 10 normal images gives very different trade-offs, so the two last columns say more about a first version than the AUROC does: AnomalyDINO finds 69 of 100 defects and flags 9.6 % of normal images, PaDiM and WinCLIP flag under 2 % but find only 15 and 12 defects, EfficientAD finds 54 but flags 27 %. No version reaches Likely: the cards ask for more defect images and more normal ones. WinCLIP ran with its default object name (`object`); naming the object was not tried. Its rows here and under Defects of position were measured when its image score was its largest window; the score now comes from the whole image (see `ano-winclip` below).

## Defects of position

A defect that is about where a part sits (shifted, tilted, missing or covered) is not abnormal in any patch: every
patch looks like a patch of a good image. The patch families (`ano-anomalydino`, `ano-musc`, `ano-winclip`) score
such defects little better than chance, while a global embedding of the whole image separates them. Measured on a
small set of 16 labelled photos of one object (8 Normal, 8 Defect, defects of that kind), leave-one-out AUROC
[Measured; n = 8 against 8, so a standard error near 0.1]:

| Method | 224 px | 448 px | 672 px |
|---|---|---|---|
| `ano-anomalydino`, DINOv2 ViT-S/14 | 0.67 | 0.78 | 0.86 |
| `ano-anomalydino`, DINOv2 ViT-B/14 | | 0.95 | |
| `ano-musc`, DINOv2 ViT-S/14 | 0.39 | 0.33 | 0.42 |
| `ano-winclip`, zero-shot | 0.47 | | |
| global embedding (CLS), DINOv2 ViT-S/14, centroids of both classes | 0.75 | 0.84 | |
| global embedding (CLS), DINOv3 ViT-S/16, centroids of both classes | 0.95 | 1.00 | |
| global embedding (CLS), DINOv3 ViT-S/16, nearest Normal image only | 0.91 | 0.91 | |

A centre crop before the resize moved the DINOv2 ViT-S/14 global score from 0.84 to 0.92 and did not help the
other backbones, which are already at 0.98 to 1.0 on the whole frame. `ano-dinomaly` was not measured: it asks for
10 Normal images and the set has 8.

What the application does about it: the card of an anomaly version carries `levels.separation` (`status`, `auroc`):
from 3 labelled Normal and 3 labelled defect images on, `overlap` when the AUROC of their scores is under 0.7, and
the card then says that these defects are not told apart yet and points to the Classification type (Normal and
Defect as classes), the better start for defects of position.

## `ano-patchcore`

PatchCore keeps the mid-level features of every Normal image (layers 2 and 3 of a WideResNet-50-2 trained on
ImageNet, each averaged over 3 x 3 neighbours, the second one resized to the grid of the first, 1536 numbers per
patch on a grid of the input over 8) and shrinks them to a coreset: a greedy k-centre selection, computed on a random
projection to 128 numbers, that keeps the patches that cover all the others (`coreset_ratio`, at least 1024 rows or
the whole bank when it is smaller). A patch of a new image scores its Euclidean distance to the nearest bank patch;
the image scores its largest patch. There is no foreground mask. Nothing is trained and the bank is the artefact
(`bank.npz`, float32).

The leave-one-out score of a Normal image is taken against the coreset rows that come from other physical parts. It
fits many Normal images best (hundreds): with 1 to 5 the DINOv2 family is the better choice. The backbone is the
component `wideresnet` (the weights of the pinned commit are downloaded with consent like those of the other
backbones); the weights were trained on ImageNet-1k, so they carry the research terms of that dataset (the same
holds for the ConvNeXt and EfficientNet backbones of classification). Worker: `ml/workers/patchcore.py`, coreset in
`ml/workers/_coreset.py`.

## `ano-padim`

PaDiM joins the features of layers 1, 2 and 3 of a ResNet trained on ImageNet on one patch grid (the input over 8),
keeps `features` of their channels at random (100 by default, the same for every image) and gives each position of
the grid one Gaussian from the Normal images: a mean and a covariance with 0.01 added to the diagonal. A patch of a
new image scores its Mahalanobis distance to the Gaussian of its position; the image scores its largest patch. There
is no foreground mask, and because every position has its own Gaussian the images have to be aligned (the same
framing); with a moving object or a changing pose it does worse than `ano-patchcore`. The fit is closed form, so the
leave-one-out score of a Normal image leaves out its whole physical part exactly, by subtracting its sums from the
total. The artefact (`bank.npz`) holds a `features` x `features` matrix per position, so it grows with the square of
`features` and with the grid. Worker: `ml/workers/padim.py`, Gaussian in `ml/workers/_gaussian.py`.

## `ano-efficientad`

EfficientAD is the only family of the anomaly type that trains a network for each project. A frozen teacher (a patch
description network with the weights of the authors, 384 channels on a 64 x 64 grid for a 256 x 256 image) describes
every patch; a student of the same shape, with twice the channels, is trained on the Normal images to reproduce the
teacher (its first half) and an autoencoder (its second half), and the autoencoder is trained to reproduce the
teacher through a bottleneck, which catches logical errors the student, which sees only small patches, cannot. Each
step uses one Normal image and one penalty image from Imagenette, on which the student is pushed away from the
teacher so it does not imitate the teacher outside the Normal images; the loss on the Normal image is taken on its
hardest patches (the 0.1% farthest from the teacher). The map is the mean of the student's distance to the teacher
and of its distance to the autoencoder, each put on a scale given by the 90th and 99.5th percentiles of the maps of
images left out of the training; the image scores its largest value.

The images left out are whole near-duplicate groups (a fifth of the Normal images, at least 5 and at most half of them, so that
there are scores to choose a threshold from; at least one group when there are two groups or more): they give the scale and, as the Normal images were not trained on, the scores the
threshold is chosen from. It needs about 10 Normal images; with fewer, or a single group, every Normal image is
trained on and no threshold can be chosen from them. Training is slow on a CPU and the parameter `steps` (2000 by
default; the paper uses 70000) sets how long it takes. The teacher zip and the Imagenette archive are downloaded
with consent and checked against their pinned SHA-256 (`url` in the component files); no GPU is required.
Worker: `ml/workers/efficientad.py`, networks in `ml/workers/_efficientad.py`.

## `ano-winclip`

The one family of the anomaly type that needs no Normal image: it works from sentences. For an object name
(`object_name`, "object" by default) it writes the normal and the abnormal state in 12 templates (flawless, perfect,
without defect... against damaged, broken, with defect...), embeds them with the text tower of CLIP and averages each
state. Every image is cut into windows of 2 x 2 and of 3 x 3 patches at stride 1 on the 14 x 14 patch grid; each window
goes alone through the image tower (its patch tokens and the class token, as in the paper), and its abnormal
probability is the softmax of its similarities to the two states. A patch takes the harmonic mean of the windows that
contain it, so one confident normal window clears it; the map is the mean of the scales and of the abnormal probability
of the whole image. The image score is that probability of the whole image, as in the paper: the largest window alone
ranks the images close to chance.

With Normal images (`shots`, 4 by default, 0 for sentences only) the bank is the windows of that many of them and the
tokens of their patches in the context of the whole image; the few-shot map is the mean over those scales of half of
one minus the cosine similarity to the nearest bank row. The map is then the mean of the zero-shot and few-shot maps,
and the image score the mean of the probability of the whole image and of the largest value of the few-shot map. The
Normal images in the bank are scored against the rows of the other physical parts, the others against the whole bank,
so the scores the threshold is chosen from are out of sample; below 5 Normal images there is still no threshold and no
suggestion, as for every family. The family declares `needs.min_per_class` 0, so a learning with no Normal image is
allowed when this family is chosen (the maps are made, the threshold waits for Normal images). The prompt wording
matters [Fact: paper], and the family is weak on logical defects. It needs the extra `openclip` (`open_clip_torch`);
the weights are downloaded with consent, checked against their pinned SHA-256. Worker: `ml/workers/winclip.py`,
prompts and window scoring in `ml/workers/_winclip.py`.

## `ano-dinomaly`

Dinomaly trains, for each project, a light decoder against a frozen DINOv2 encoder with registers. The encoder gives the
patch tokens of eight middle blocks; a bottleneck (an MLP over the eight, with dropout on its input so the decoder cannot
copy) feeds eight transformer blocks, each rebuilding the tokens of one block of the encoder. The distance of a patch is
one minus the cosine between the encoder and decoder tokens, taken on two groups of layers; the loss weighs the patches
that are already well rebuilt down to a tenth. The scale of the map and the scores the threshold is chosen from come from
whole near-duplicate groups left out of the training (a fifth, at least 5 and at most half of them), as for
`ano-efficientad`. Few Normal images (under about 30) can make the decoder learn the images by heart, so
`ano-anomalydino` is the choice there. Decoder blocks use the plain attention of the transformer, not the linear attention
of the authors. The artefact (`bank.npz`) holds the decoder, which grows with the width of the encoder. The authors ask
that their work is acknowledged in derived work; the family card says so. Worker: `ml/workers/dinomaly.py`, decoder and
losses in `ml/workers/_dinomaly.py`.

## `ano-musc`

MuSc needs no Normal label: it scores each image against the other images of the set, assuming most of them are normal.
The features are those of four middle blocks of DINOv2 (their patch tokens averaged over 3 x 3 neighbours, each
normalised, joined; a dot product is the mean cosine of the blocks). For every patch of an image and every other image of
the pool it takes the distance to the nearest patch of that image, and the score of the patch is the mean of the smallest
`closest_share` of those distances (10% by default, at least one image): a normal patch has look-alikes in most images, a
defect in few. The image scores its top 1% patches. The pool of a learning is the Normal images, when there are any (they
are known to be normal; their features are the bank), and the images to predict; an image is never compared with itself
or with the images of its own physical part. With no Normal image the bank is empty and the family still works, so it
declares `needs.min_per_class` 0. It fails when defects are common in the pool, and a pool under about 20 images is weak;
it is never a verdict, only an order to look in (the threshold needs 5 Normal images, as for every family). The cost
grows with the square of the pool: every image is compared with every other. The licence is MIT, and the authors offer a
commercial licence on request. Worker: `ml/workers/musc.py`,
scoring in `ml/workers/_musc.py`.

## `ano-embedding`

The whole image is one vector, the class token of DINOv3 ViT-S/16 after its last norm, L2-normalised. A Normal image
is one row of the bank (`bank.npz`); an image scores one minus the cosine to its nearest row (the mean over the `k`
nearest). The leave-one-out scores of the Normal images, taken without the image and its near-duplicate group, give
the threshold as for the other families. The map of an image has one cell (its score), so there is no region to
show, and the foreground mask is not used. The backbone is the `dinov3` component the classification families use
(timm copy, not gated; the DINOv3 License is recorded in every card). Worker: `ml/workers/globalembedding.py`, on
the AnomalyDINO worker.

It is the family for defects of position and layout (a part shifted, tilted, missing or covered), which no single
patch shows: on a set of 16 labelled photos of one object (8 Normal, 8 Defect, defects of that kind) the leave-one-out
AUROC of the nearest Normal image is 0.91 at 224 px and 0.91 at 448 px, against 0.33 to 0.47 for `ano-musc` and
`ano-winclip` and 0.67 to 0.86 for `ano-anomalydino` with the same backbone size [Measured; n = 8 against 8, a
standard error near 0.1]. It is not a general replacement. On two texture-defect sets (KolektorSDD, 347 Normal and
52 defect images; Magnetic Tile, 952 Normal and 392 defect images; a bank of 10 Normal images, 30 Normal and 30
defect images scored, three draws) the AUROC was 0.89 (224 px) and 0.94 (448 px) on KolektorSDD and 0.74 and 0.75
on Magnetic Tile, against 0.92 and 0.95, and 0.79 and 0.77, for the patch k-NN on the same backbone and images
[Measured]. So the patch families stay the choice for flaws of texture and surface, and this one is offered for
defects of position and layout.

