# Anomaly and defects

Learns what "normal" looks like from images labelled with the reserved **Normal** class and scores how far each
image and each region is from it. It says "abnormal", not which defect; the defect type comes from a classification
of the abnormal region (`ano-derived-type`). Primary metric: image AUROC (AUPRO at FPR 30%, pixel AUROC and F1 at the
chosen threshold also reported; pixel metrics need defect masks on check images).

## Families

| Family id | Method | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `ano-anomalydino` | k-NN of DINOv2 patches against a bank of normal patches; top-1% aggregation; foreground mask | Apache-2.0 (method repo and DINOv2) [Fact]; own implementation validated against Anomalib | DINOv2 ViT-S/14 (best on simple scenes), ViT-B/14 (complex scenes) | good at 448 / good | 448 or 672 | backbone; bank stays NumPy | proven: MVTec AD 1-shot I-AUROC 96.5 / 96.6 at 448 / 672 [Fact] | planned |
| `ano-patchcore` | Memory bank of mid-level CNN patches with coreset subsampling | Apache-2.0 (Anomalib) [Fact] | WideResNet-50 [Estimate: about 270 MB] | fair / good | 256 to 320 | yes (Anomalib OpenVINO and ONNX) | proven with many normals (up to 99.6); 83.4 at 1 shot [Fact] | planned |
| `ano-padim` | Gaussian per patch position | Apache-2.0 (Anomalib) | ResNet-18 / WideResNet-50 | good / good | 256 | yes | practical; needs aligned images | planned |
| `ano-efficientad` | Student-teacher + autoencoder (trained) | Anomalib Apache-2.0; pretrained teacher weights [Verify] | S, M | slow / good | 256 | yes | practical | planned |
| `ano-derived-type` | Crop each abnormal region and classify it with the current classification memory | inherits | none | good / good | crops | via sources | composition [Estimate] | planned |

Parameters: `variant`, `resolution` (448 default), `k` (1), `aggregation` (`top1pct`), `foreground_mask` (on),
`coreset_ratio` (PatchCore, 0.1), `threshold` (`auto` = chosen by cross-validation on normal images, never on the
check set).

**Recommended**: GPU `ano-anomalydino` ViT-S/14 at 672 px (ViT-B/14 offered for cluttered scenes); CPU
`ano-anomalydino` ViT-S/14 at 448 px. `ano-patchcore` is the comparison family when there are hundreds of normal
images.

**Continual learning**: each new Normal image adds its patches to the bank; the threshold is recomputed. A defect
image wrongly labelled Normal pollutes the bank, so the review queue shows the most anomalous "normal" images
first.

Hard data: subtle high-resolution defects (MVTec AD 2: state of the art below 60% AU-PRO [Fact]) need tiling or
higher resolution, at a much higher cost.

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).
