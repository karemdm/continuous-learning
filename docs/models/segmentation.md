# Segmentation

Two functionalities share the mask tools.

| Functionality | Output | Data | Primary metric |
|---|---|---|---|
| `instance_segmentation` | one mask per object | `objects` with `kind: mask` or `polygon`, each object separate | mask mAP50 |
| `semantic_segmentation` (regions) | a class per pixel; amorphous findings (stains, corrosion, opacities) | the union of masks and polygons of each class; imported masks; images marked complete give negative pixels | mIoU (Dice and per-class IoU also reported) |

Diffuse borders give modest IoU even between people; region suggestions are a coarse pre-annotation that the
person fixes with brush and eraser [Estimate, RESEARCH.md].

## Semantic segmentation (regions)

| Family id | Network | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `sem-memory-dense` | Logistic regression or one-layer MLP per patch on frozen DINOv2 patches; bilinear upsampling, optional edge refinement | Apache-2.0 | DINOv2 ViT-S/14, ViT-B/14 | good at 448 / good | 448 (32x32 patches), 672; patch label = mask fraction | yes (backbone + head) | proven (DINOv3 linear 47.0 ADE20k with S/16) | planned |
| `sem-matching-patchknn` | k-NN of each patch against labelled patches | Apache-2.0 | same | good / good | same | backbone only | practical | planned |
| `sem-finetune-unet` | U-Net with a timm encoder (segmentation_models_pytorch) | MIT [Verify]; encoder weights per checkpoint [Verify] | ResNet / EfficientNet / ConvNeXt encoders | slow / good | any multiple of 32 | yes | proven (supervised) | planned |
| `sem-finetune-segformer` | SegFormer | NVIDIA non-commercial licence [Verify]: research only | B0 to B5 | slow / good | 512 px | yes [Verify] | proven (supervised) | planned |
| `sem-matching-insid3` | INSID3, in-context segmentation on frozen DINOv3 | Code Apache-2.0; DINOv3 weights gated [Fact] | DINOv3 sizes | slow / good | per paper | [Verify] | experimental (+7.5 mIoU over SAM-based methods [Fact]) | planned |

Parameters: `variant`, `resolution` (448 default, 672 on GPU for small findings), `head` (`logistic`, `mlp`),
`patch_label_threshold`, `refine_edges`; fine-tune: `encoder`, `epochs`, `lr`, `tile_size`.

**Recommended**: GPU `sem-memory-dense` ViT-B/14 at 448 px (672 for small findings); CPU `sem-memory-dense` ViT-S/14
at 448 px. Fine-tuning (`sem-finetune-unet`) recommended on GPU from about 50 images with masks.

**Continual learning**: patches of new masks join the training set and the head is refitted (seconds); patch grids
are cached (fp16, opt-in, with a disk ceiling).

## Instance segmentation

| Family id | Network | Licence | Variants and weights | CPU / GPU | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|
| `ins-derived-boxsam` | Boxes from any current detection version, each refined to a mask by a SAM 2.1 box prompt | Apache-2.0 (+ the detector's) | SAM 2.1 tiny to large | batch / good | components | practical | planned |
| `ins-matching-ntt` | SAM 2.1 automatic masks + DINOv2 exemplar matching (as in detection, keeping masks) | Apache-2.0 | as `det-matching-ntt` | batch / good | partial | practical | planned |
| `ins-finetune-rfdetr` | RF-DETR segmentation head | Apache-2.0 [Verify] | [Verify] | slow / good | [Verify] | experimental | planned |
| `ins-finetune-maskrcnn` | Mask R-CNN (torchvision) | BSD-3 code; COCO-pretrained weights [Verify] | ResNet-50 FPN about 170 MB [Estimate] | slow / good | yes [Verify] | proven (supervised) | planned |

SAM alone does not tell classes apart in few-shot segmentation (FSSDINO [Fact]); class identity always comes from
the DINOv2 matching or the detector.

**Recommended**: GPU under 30 instances per class `ins-matching-ntt`, from 30 `ins-derived-boxsam` on top of
`det-finetune-rfdetr`; CPU `ins-derived-boxsam` with SAM 2.1 tiny as a background job.

**Continual learning**: as detection (exemplars grow; fine-tune periodic with replay).

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).
