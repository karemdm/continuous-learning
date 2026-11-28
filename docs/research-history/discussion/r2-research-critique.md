# R2: CV research critique of r1-mlops.md

Author: CV research scientist. Sources: my own r1-research.md, where [Fato] items have links. Everything else here is [Estimativa]. Read-only.

## 1. Phase-1 slice
- **Mostly right.** A global embedding plus a memory head is the cheapest slice that shows "learns from tens of images and keeps learning". The evidence is SimpleCIL (IJCV) and RanPAC.
- **Gap:** global embeddings of whole images suit "which texture or pattern is this image", but they are weak for **small defects or regions inside large images** [Estimativa]. The owner's question is about textures, defects and amorphous regions.
- **Adjustments:**
  - (a) Add the **RanPAC-style head** (random projection + ReLU + ridge regression) in phase 1. It is closed-form NumPy, about 30 lines, CPU, seconds, and usually beats prototypes and logreg on frozen pre-trained features [Fato: RanPAC 2307.02251, PILOT]. Keep prototype as the 1-shot fallback.
  - (b) Bring **AnomalyDINO forward to phase 2**, before SAM 3. Reasons: CPU-feasible (ViT-S, `faiss-cpu`); no gated weights and no large download; needs only "normal" images; 96.6 I-AUROC on MVTec at 1-shot [Fato, Table 2, 2405.14529]. It is the best-supported answer to "defects" and has low integration risk.
  - (c) Make the patch-token output (`mode: patches`) part of the phase-1 worker change, even if only the anomaly and dense heads use it later. That avoids a second refactor of `embed.py`.
  - (d) Phase 1 needs a **tiling / multi-crop option** (for example a 2×2 grid plus a global view, with max or mean pooling). Stretching to 224 removes small defects.
- **Dense patch head** (a linear or logreg classifier on patch tokens for semantic regions): phase 3 alongside INSID3, not phase 1. It needs mask labels and a mask-to-patch label path.

## 2. Backbone
- **Default:** DINOv2 **ViT-B/14** for quality, with **ViT-S/14** as the "fast / CPU" option. On 50–500 images the cost difference is minutes, and B is clearly better on fine-grained tasks [Estimativa].
- **Anomaly:** use **ViT-S**. The AnomalyDINO paper finds S best on MVTec [Fato, §C.3].
- **Use timm registry names** (`vit_*_dinov2.lvd142m`). Those are the Apache-2.0 main weights. Never wire the XRay-DINO or Cell-DINO weights, which are FAIR **non-commercial** [Fato, dinov2 README].
- **DINOv3** (ViT-S/B/L, and the distilled ConvNeXt variants) is acceptable here as a phase-1.5 option behind the licence gate.
  - The licence is royalty-free but gated, has an indemnity clause, bans ITAR and military use, and requires shipping the licence text [Fato, LICENSE.md].
  - It is the better choice for **dense** tasks (INSID3 and FSSDINO are built on it), so it should become the default for patch, dense and in-context work once the token and cache policy is decided.
  - Record the licence in the model card so a future commercial use is visible.
- **Replace mobilenet/resnet18 embeddings:** yes for similarity, uniqueness and active-learning diversity, once the foundation-embedding cache exists. That gives one embedding serving every feature, with no second extraction. Keep mobilenet only as a "no-download / tiny CPU" fallback. ImageNet CNN features at 224 are poor for texture and near-duplicate structure [Estimativa].

## 3. P3 detection order (one heavy job at a time; downloads temporary under #643)
1. **No-Time-to-Train-style matching** with SAM 2.1 + DINOv2.
   - All Apache, not gated, no token.
   - SAM 2.1 tiny/small is 39–46M parameters and DINOv2 is already cached, so the temporary download is about 100–200 MB per job, which works under #643.
   - The reference set is the growing human-label memory, so it reuses the phase-1 store.
   - Reported 22.4 on CD-FSOD with no training [Fato]. Expect lower numbers with small SAM sizes [Estimativa].
2. **SAM 3 / 3.1 exemplars** only after the persistent-cache, HF-token and licence-gate decisions (3–3.5 GB, gated). Best published 10-shot numbers (RF100-VL 36.5, ODinW 71.8) [Fato]. GPU only.
3. **INSID3** for semantic and amorphous regions. Apache code with DINOv3 weights, so it follows the DINOv3 gate. Belongs with the dense head, not with detection.
4. **OWLv2:** fallback only. CPU-feasible, but image-only prompting is weak out of domain: MQ-GLIP image-only scored 6.4 on RF100-VL [Fato]. That makes OWLv2's weakness an estimate by analogy.
- **FSOD-VFM** is stronger (31.6 on CD-FSOD) but has an unverified UPN licence and needs about 2.4 s per image on an A40. Track it, but don't integrate it yet.

## 4. Gate and evaluation
- **The gate is sound in shape. The thresholds are too tight for tens of labels.**
  - With n = 30, one image moves accuracy by 3.3 points.
  - A per-class drop of ≤0.05 on a class with 3 validation images is pure noise.
- **Rule proposals:**
  - Make the paired bootstrap (same validation images, candidate minus current) the decision, rather than the point tolerance.
  - Treat the verdict as inconclusive unless the 95% CI excludes a meaningful drop.
  - Apply the per-class check only for classes with at least 10 validation instances; otherwise report it without gating.
  - Prefer McNemar-style paired comparison for classification.
- **Minimum validation size [Estimativa]:**
  - Classification: ≥10 per class (≥5 to show a number, flagged "very uncertain").
  - Detection: ≥30–50 instances per class.
  - Segmentation: ≥20 masked images.
  - Anomaly: ≥10 anomalous plus ≥20 normal images.
  - Below these, show "not enough validation data" and never pass a gate automatically.
- **Metrics:**
  - Classification: macro-F1 plus per-class recall, balanced accuracy, coverage / "unknown" rate at the chosen threshold, and a calibration check (ECE) for the score threshold.
  - Detection: report both mAP50 and mAP50-95. Gate on **mAP50** in the few-shot regime: box tightness is noisy with few labels, and mAP50 is what matters for pre-annotation.
  - Instance segmentation: mask mAP50.
  - Semantic / amorphous regions: mIoU plus per-class IoU and boundary F-score. IoU punishes fuzzy borders, so also report Dice.
  - Anomaly: image AUROC plus **PRO (AUPRO up to 30% FPR)** and pixel AUROC; also F1 at the chosen threshold, which is what the user experiences.
  - Open set: false-accept rate on a held-out "other" class, if the user marks images as "none of these".
- **Gate on pre-annotation usefulness as well:** the share of predictions accepted unchanged in review. It is cheap to log and is the product's real KPI [Estimativa].

## 5. Wrong or missing
- **Anomaly: own code vs Anomalib.** Own code is fine for the core: AnomalyDINO is a k-NN on patch tokens (the original repo is Apache and has a CPU faiss path).
  - Port the details that matter: masking or zero-shot foreground masking, top-1% aggregation, resolution 448/672.
  - Validate the port against the paper's MVTec 1-shot numbers on a few categories before shipping.
  - Anomalib's PRO implementation is a useful reference for correctness.
- **Missing: active-learning cold start.** With fewer than 5 labels per class, uncertainty sampling is unreliable. Start with diversity (k-center on embeddings) and switch to margin plus diversity after a few rounds [Estimativa].
- **Missing: stratification across groups** (video frames, same scene). Near-duplicates across train and validation inflate the metric. Split by group or by similarity cluster.
- **Timing:** plausible as order of magnitude.
  - DINOv2-B on CPU at 448 px (needed for the anomaly method and small defects) is about 4× the 224 px cost [Estimativa].
  - SAM 3 on CPU: a community OpenVINO export reports about 8.5 s per image [Fato, community, unverified], so "hours for 500" is right.
- **Missing: an image-size policy.** The DINO patch size is 14 for v2 and 16 for v3, and input sizes must be multiples of it.
