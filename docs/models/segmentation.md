# Segmentation

One annotation type, `segmentation`, holds the polygons and masks of a project: each polygon or mask is one object
of its class. Whether a model gives separate objects or the class of each pixel is the **output of the model**,
declared by its family (`produces`), not a property of the project; both kinds of family are offered in a
segmentation project.

| Model output | Families | Output file | What it gives | Primary metric |
|---|---|---|---|---|
| Separate objects | `ins-*` | `instance_masks` | one mask per object | mask mAP50 |
| Class of each pixel | `sem-*` | `region_probs` | a class per pixel; amorphous findings (stains, corrosion, opacities) | mIoU (Dice and per-class IoU also reported) |

A family of the segmentation functionality must declare the output of its prefix, or the manifest is refused. A
model of separate objects learns from each object; a model of the class of each pixel learns from the union of the
objects of each class, the later object winning where two classes overlap, and images marked complete give
negative pixels.

Diffuse borders give modest IoU even between people; region suggestions are a coarse pre-annotation that the
person fixes with brush and eraser [Estimate, RESEARCH.md].

## Labels: polygons and masks

The type keeps its block `types.segmentation` in the label file of the image, with its own `rev`, `complete` and
`absent`, as detection does ([ARCHITECTURE.md 3.2](../ARCHITECTURE.md)). An object is either:

- a **polygon**: `{"kind": "polygon", "points": [[x, y], ...], "holes": [[[x, y], ...], ...]}`, vertices relative
  to the image (0 to 1), at least three, rounded to 1e-6; or
- a **mask**: `{"kind": "mask", "png": "masks/<image_id>/<object_id>-<hash>.png", "bbox": [x, y, w, h], "area": a}`, a 1-bit PNG of the size of
  the image, one file per object, sent as a PNG (base64) or as a COCO run-length (`{"size": [h, w], "counts":
  [...]}`, column-major, starting with background).

Each object also has its class id and provenance; `bbox` and `area` of a mask are relative to the image. The server converts a
polygon to a mask (pixel centres, even-odd rule) and a mask to polygons (outer border and holes, simplified with a
tolerance in pixels, 0.5 by default, at most 20); a mask in several parts gives one polygon per part. The regions
of a class are read as the union of every object of the class, the later object winning where two classes
overlap. Mask files are written before the label, under a name that changes with the content, and the
files no label points to are removed after each write.

**Projects of the earlier types.** A project made with the earlier `instance_segmentation` or
`semantic_segmentation` types is migrated the first time it is opened: the type becomes `segmentation` and every
label keeps its objects. A project that had both joins the classes by name (the classes of the second type take
the class of the same name, or keep their own), keeps the objects of both types and writes the merge to
`project.log`.

Labels come in from files with Data > Import with labels: COCO (polygons, uncompressed and compressed RLE,
`iscrowd`), YOLO-seg, CVAT XML 1.1 (`<polygon>`, `<mask>`) and a folder of mask PNG files next to the images (a
class per pixel value, named by a `classes.txt` or `data.yaml` when there is one; the id of an object per pixel when an
`instances.json` gives the class of each id; or one binary mask per class in `masks/<class>/<image>.png`). The preview counts the masks and
polygons found, lists each class name (or pixel value) to map to a class, and says that every object is kept: a
polygon stays a polygon and the rest become masks; in a mask file each connected part of a value is one object.
Overlapping objects are kept as they are. Shapes that are not regions (boxes, lines, points), crowd regions (COCO
`iscrowd`, many objects in one) and shapes with no pixel inside the image are refused and counted with their
reason ([ARCHITECTURE.md 3.2](../ARCHITECTURE.md)).

**Export** (the same Export menu and subsets as boxes) writes the polygons and masks of the label, never the
reference. The person chooses the output, and the formats follow it:

| Output | Formats |
|---|---|
| Separate objects | COCO, YOLO-seg, CVAT XML, mask PNG of object ids |
| Class of each pixel | mask PNG of classes, one binary mask per class |

A format that does not write the chosen output is refused (`export_output_format`); the manifest records the
output. COCO (`annotations.json`) and YOLO-seg (`labels/*.txt`, `classes.txt`, `data.yaml`) put the images flat in
`images/`. In COCO a
polygon without holes is a polygon in pixels, and a polygon with holes or a mask is an uncompressed run-length, so the holes
are kept. YOLO-seg has only outlines: a mask is traced along the edges of its pixels (one line per part) and a hole is joined
to the outer ring by a seam, which fills the same pixels when the file is read back. Importing an export gives the same pixels.

CVAT XML writes a `<polygon>` for a polygon without holes and a `<mask>` (the runs inside its box) for a mask or a polygon with holes.

Mask PNG writes pixels only. For the class of each pixel `masks/<name>.png` holds the class of each pixel (0 is the
background, the later object winning where two overlap) and `classes.txt` names the values (`background` first),
so the folder imports back as a folder of masks; for separate objects the PNG holds the id of each object (8 or 16
bits, the later object winning where two overlap) and `instances.json` gives the class of each id. One binary mask
per class (`masks/<class>/<name>.png`, 0 and 255, the union of the objects of the class) is a second layout of the
class of each pixel.

The masks an import paired with the images become labels once each pixel value is given a class: one object per
connected part of each value. As for boxes, some images teach and the rest can be kept
to measure; a reference is never shown in Label and never teaches. "Keep to measure" and "use as examples"
move polygons and masks between the label and the reference.

Label draws and edits polygons with the polygon tool (holes with Cut, vertices snapped to other polygons and to
the border) in the same workspace as boxes, and paints masks with the brush and the eraser: a stroke makes or
extends one object. A painted mask is saved as a 1-bit
PNG at the size of the image, pixel for pixel what the screen shows; a very large image is painted on a reduced
working grid and scaled up with nearest neighbour when saved (docs/UX.md, 4.1). Images come in and go out through
Data.

## Class of each pixel (`sem-*`)

| Family id | Network | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `sem-memory-dense` | Logistic regression or one-layer MLP per patch on frozen DINOv2 patches; bilinear upsampling, optional edge refinement ([card](../../src/continuous_learning/ml/families/sem-memory-dense/README.md)) | Apache-2.0 | DINOv2 ViT-S/14, ViT-B/14 | good at 448 / good | 448 (32x32 patches), 672; patch label = mask fraction | planned (backbone + head) | proven (DINOv3 linear 47.0 ADE20k with S/16) | available |
| `sem-matching-patchknn` | k-NN of each patch against labelled patches | Apache-2.0 | same | good / good | same | backbone only | practical | planned |
| `sem-finetune-unet` | U-Net with a timm encoder (segmentation_models_pytorch) | MIT [Verify]; encoder weights per checkpoint [Verify] | ResNet / EfficientNet / ConvNeXt encoders | slow / good | any multiple of 32 | yes | proven (supervised) | planned |
| `sem-finetune-segformer` | SegFormer | NVIDIA non-commercial licence [Verify]: research only | B0 to B5 | slow / good | 512 px | yes [Verify] | proven (supervised) | planned |
| `sem-matching-insid3` | INSID3, in-context segmentation on frozen DINOv3 | Code Apache-2.0; DINOv3 weights from the timm copies, not gated, `custom` licence [Fact] | DINOv3 sizes | slow / good | per paper | [Verify] | experimental (+7.5 mIoU over SAM-based methods [Fact]) | planned |
| `sem-finetune-eomt` | EoMT: DINOv2 ViT as segmenter with learned queries, no decoder | Code and weights MIT, ungated [Fact] | small about 24 M, base about 94 M, large about 316 M parameters | slow, warned / good | 512 px, sliding window | [Verify] | experimental (CVPR 2025) | planned [#451](https://github.com/karemdm/continuous-learning/issues/451) |
| `sem-matching-seggpt` | SegGPT: in-context segmentation from example image + mask pairs, no training | Code MIT, weights Apache-2.0, ungated [Fact] | ViT-L about 371 M parameters | not viable (GPU only) / good | 448 px | [Verify] | experimental | planned [#454](https://github.com/karemdm/continuous-learning/issues/454) |
| `sem-matching-sansa` | SANSA: few-shot segmentation on frozen SAM 2 with light adapters | Code MIT; adapters on Google Drive, no hash [Verify] | SAM 2 Large adapters | not viable (GPU only) / good | 640 px | [Verify] | experimental (NeurIPS 2025) | planned [#456](https://github.com/karemdm/continuous-learning/issues/456) |
| `sem-prompt-clipseg` | CLIPSeg: regions from a text or example-image prompt on frozen CLIP | Apache-2.0, ungated [Fact] | about 151 M parameters | good / good | about 352 px [Verify] | [Verify] | practical as a starter, modest IoU [Estimate] | planned [#461](https://github.com/karemdm/continuous-learning/issues/461) |
| `sem-matching-gfsam` | GF-SAM: training-free few-shot regions, graph-selected prompts for SAM | Code MIT [Fact]; SAM and DINOv2 weights Apache-2.0 [Verify] | SAM ViT-H + DINOv2 | not viable (GPU only) / good | per config | no | experimental (NeurIPS 2024) | planned [#482](https://github.com/karemdm/continuous-learning/issues/482) |
| `sem-matching-sine` | SINE: in-context semantic and instance masks on DINOv2-L, one forward pass | BSD-2 academic only, commercial on request: research only [Fact]; weights on Google Drive, no hash [Verify] | DINOv2-L checkpoint | not viable (GPU only) / good | [Verify] | [Verify] | experimental (NeurIPS 2024) | planned [#483](https://github.com/karemdm/continuous-learning/issues/483) |
| `sem-matching-matcher` | Matcher: one-shot segmentation, DINOv2 matching prompts SAM | BSD-2 academic only, commercial on request: research only [Fact]; SAM and DINOv2 weights Apache-2.0 [Verify] | SAM ViT-H + DINOv2-L | not viable (GPU only) / good | no | proven as the reference baseline (ICLR 2024) | planned [#484](https://github.com/karemdm/continuous-learning/issues/484) |
| `sem-prompt-seem` | SEEM / X-Decoder: open-vocabulary text and visual prompts, semantic and instance | Code Apache-2.0; SEEM weights tagged AFL-3.0, ungated [Fact] | SEEM v0, v1, X-Decoder | not viable (GPU only) / good | [Verify] | [Verify] | experimental; stale code (2023 to 2024) [Fact] | planned [#486](https://github.com/karemdm/continuous-learning/issues/486) |
| `sem-finetune-nnunet` | nnU-Net: self-configuring U-Net for medical and microscopy data, trained from scratch | Apache-2.0, no weights to download [Fact] | 2D configuration first | very slow / good | set by the dataset fingerprint | no upstream export [Verify] | proven (supervised, medical reference) | planned [#463](https://github.com/karemdm/continuous-learning/issues/463) |
| `sem-finetune-birefnet` | BiRefNet: high-resolution masks for thin structures (binary per class) | Code and weights MIT, ungated; Swin weights [Verify] | lite about 44 M, base about 221 M parameters | not viable for training (GPU only) / good | 1024 px, HR 2048 | yes (community mirrors) | proven (DIS5K) | planned [#465](https://github.com/karemdm/continuous-learning/issues/465) |
| `sem-finetune-dfineseg` | D-FINE-seg semantic mode: real-time per-pixel classes | Code Apache-2.0; Cityscapes weights non-commercial: research only [Fact] | N, S, M, L, X | slow, warned / good | per config | yes (built in) | experimental (author benchmark) | planned [#466](https://github.com/karemdm/continuous-learning/issues/466) |
| `sem-matching-frost` | FROST: training-free few-shot regions, DINOv3 ViT-L/16 tokens with a density-ratio classifier, no learned head | Code Apache-2.0 [Fact]; DINOv3 timm copies not gated, `custom` licence [Fact] | DINOv3 ViT-L/16 (lvd1689m, or the satellite sat493m copy) | not viable (GPU only) / good | 1024 px | [Verify] | experimental (seventeen remote-sensing benchmarks, author results [Fact, README]) | planned [#497](https://github.com/karemdm/continuous-learning/issues/497) |

Parameters: `variant`, `resolution` (448 default, 672 on GPU for small findings), `head` (`logistic`, `mlp`),
`patch_label_threshold`, `refine_edges`; fine-tune: `encoder`, `epochs`, `lr`, `tile_size`.

**Recommended**: GPU `sem-memory-dense` ViT-B/14 at 448 px (672 for small findings); CPU `sem-memory-dense` ViT-S/14
at 448 px. Fine-tuning (`sem-finetune-unet`) recommended on GPU from about 50 images with masks.

**Continual learning**: patches of new masks join the training set and the head is refitted (seconds); patch grids
are cached (fp16, opt-in with `keep_patches`, with a disk ceiling).

### The family `sem-memory-dense` (available)

DINOv2 gives the patch grid of every image (squashed to `resolution`); the polygons and masks of each image marked
complete are pooled into the grid, and a patch learns the class that covers at least `patch_label_threshold` of it
(mixed patches are left out). The head (`logistic` or `mlp`) is fitted in NumPy on the standardised tokens, each
class weighted by the inverse of its share of the patches. The threshold of each class is chosen on the support only
(three folds of images, best patch IoU) and the probabilities are remapped so it falls at 0.5, the default
`region_threshold`; the manifest says `provides_scores: true`, so the levels and the threshold slider of the review
apply. `refine_edges` fits the edges to the image with a guided filter on a grid four times finer. With `keep_patches`
the grids are kept in `cache/embeddings/patches/` (cleared with the cache of embeddings), under a disk ceiling. The
card of every version of regions also measures a trivial baseline on the same reference images, the position prior
of the support (`baseline`), for context. Method, variants and limits: the
[card](../../src/continuous_learning/ml/families/sem-memory-dense/README.md).

## Separate objects (`ins-*`)

| Family id | Network | Licence | Variants and weights | CPU / GPU | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|
| `ins-derived-boxsam` | Boxes from any current detection version, each refined to a mask by a SAM 2.1 box prompt | Apache-2.0 (+ the detector's) | SAM 2.1 tiny to large | batch / good | components | practical | planned |
| `ins-matching-ntt` | SAM 2.1 automatic masks + DINOv2 exemplar matching (as in detection, keeping masks) | Apache-2.0 | as `det-matching-ntt` | batch / good | partial | practical | planned |
| `ins-finetune-rfdetr` | RF-DETR segmentation head | Apache-2.0 [Verify] | [Verify] | slow / good | [Verify] | experimental | planned |
| `ins-finetune-maskrcnn` | Mask R-CNN (torchvision) | BSD-3 code; COCO-pretrained weights [Verify] | ResNet-50 FPN about 170 MB [Estimate] | slow / good | yes [Verify] | proven (supervised) | planned |
| `ins-finetune-eomt` | EoMT instance masks from learned queries, no detector | Code and weights MIT, ungated [Fact] | small about 24 M, base about 94 M, large about 316 M parameters | slow, warned / good | [Verify] | experimental (CVPR 2025) | planned [#452](https://github.com/karemdm/continuous-learning/issues/452) |
| `ins-finetune-dfineseg` | D-FINE-seg: real-time detector with instance masks | Code and COCO weights Apache-2.0, ungated [Fact] | N, S, M, L, X | N and S fair, others slow / good | yes (built in) | experimental (author benchmark) | planned [#453](https://github.com/karemdm/continuous-learning/issues/453) |
| `ins-finetune-yoloseg` | Ultralytics YOLO-seg: small, fast instance masks, sizes n, s, m, l, x | AGPL-3.0 or paid Enterprise licence: `research_only` [Fact] | n, s, m, l, x [Fact] | N and S slow, warned / M to X GPU [Estimate] | yes (built in) [Fact] | mature training loop [Fact, #485] | planned [#485](https://github.com/karemdm/continuous-learning/issues/485) |
| `ins-prompt-groundedsam` | Grounded SAM 2: class name in text gives boxes (Grounding DINO), boxes give masks (SAM 2.1) | Apache-2.0, ungated [Fact] | Grounding DINO tiny or base + SAM 2.1 | batch only / good | partial [Verify] | practical (zero-shot cold start) | planned [#458](https://github.com/karemdm/continuous-learning/issues/458) |

SAM alone does not tell classes apart in few-shot segmentation (FSSDINO [Fact]); class identity always comes from
the DINOv2 matching or the detector.

**Recommended**: GPU under 30 instances per class `ins-matching-ntt`, from 30 `ins-derived-boxsam` on top of
`det-finetune-rfdetr`; CPU `ins-derived-boxsam` with SAM 2.1 tiny as a background job.

**Continual learning**: as detection (exemplars grow; fine-tune periodic with replay).

## From the files to the suggestions

A training reads the dataset view of masks (docs/models/README.md 2.4) and the family writes one `.npz` per image
(2.3.2). The core reads them one image at a time, so the memory of a job does not depend on the number of images.

- **Separate objects**: the masks at or above `score_threshold`, at most 100 per image, with the non-maximum
  suppression per class by mask IoU (`nms_iou`). Each mask is a suggestion of kind `mask`.
- **Class of each pixel**: the probabilities are stretched to the image (bilinear) and each pixel takes the class of
  the highest probability among the classes that reach their threshold (`region_threshold`, or one threshold per
  class); the pixels of a class are one suggestion of kind `region`, scored by the mean probability of its cells.
  The manifest declares `provides_scores`: it is `true` when the probabilities are real, so the review may show the
  threshold slider and the region levels; with hard masks (`false`) every region is Uncertain.

The pixels of a suggestion are PNG files under `masks/<image id>/`, never inline in the label, and the files no label
points to are removed with each write. The level of a suggestion is *Likely* from a score calibrated on the
validation images with the rule of classification and detection, counted only on the images marked complete and
the classes marked absent (a mask is right when it overlaps a reference mask of its class by IoU 0.5; a region when
its pixels overlap the union of the objects of the class by IoU 0.5); every other suggestion is *Uncertain*. A
rejected suggestion is kept, and a later guess of the same class that overlaps it by IoU 0.5 is left out until the
rejection is forgotten.

**Review.** A person answers one suggestion at a time, as for boxes. *Accept* adds the suggestion to the label as
`confirmed` (`accepted_batch` for "Accept Likely in this image", which answers several suggestions in one write);
*Correct* adds it as `corrected` with another class, with pixels the person edited, or both; *Reject* keeps it in
`rejected_suggestions` and never makes a label. A mask becomes one mask object; a region is answered as one unit
and becomes one mask object per connected part (two pixels that share an edge are in the same part). Every object
keeps `from` (model, run, level, class, score, the suggestion and its PNG), so *Undo* gives the suggestion back as
the model made it, even when the pixels were edited. A class marked "not here" on the image refuses an object of its
class (`absent_has_shapes`), and an answer to a suggestion that a newer version replaced is refused
(`suggestion_changed`) with nothing written. *Forget* on a class takes back its rejected masks and regions.

On the Label screen the suggestions of the image are drawn as a translucent fill in the colour of the class inside a dashed box (long dash Likely, short dash Uncertain), with a tag that names the class and the level in words. Enter or A accepts, E then a digit corrects the class, X rejects, Tab walks them, Ctrl+Z undoes, and "Accept Likely in this image" (Shift+A) asks once. The level toggles and the slider of the bar show only for a version with `provides_scores: true`; for hard masks the bar says that every suggestion is Uncertain.

A version has its card (family, output, parameters, counts, split, levels, artefact, timing), its `answers.json` (per
image the class, score, level, box and area of each suggestion, without pixels) and, while no version was made
current, writes the suggestions; once a person made one current only that version does. Predict runs the current
version again on the images nobody labelled.

**Routes.** The type has the routes of the other model types under `/api/projects/{id}/types/segmentation`: `POST
.../train` (a family that produces `instance_masks` or `region_probs`; any other family is refused with
`family_not_trainable`), `GET .../models` (the cards, with `output` and `provides_scores`, and the state, whose
examples are polygons and masks: `unit` is `objects`), `POST .../models/{n}/current` and `POST .../predict`. Making a
version current queues its prediction, because the answers keep no pixels: the job writes the suggestions of the
images nobody labelled with that version, replacing the ones of the version before. A version whose family can
no longer predict becomes current without a job.

The review uses the generic suggestion routes: `GET .../suggestions/{image id}` gives `masks` (id, kind, class, box,
area, score and level, never pixels), `rejected_masks` and `provides_scores` of the version that wrote them;
`GET .../suggestions/{image id}/masks/{suggestion id}.png` gives the pixels of one suggestion (an image kept to
measure that nobody has seen gives none); `POST .../review` answers one or several suggestions in one write (`ops`
with `accept`, `correct` or `reject`; `png`, a base64 PNG of the size of the image, carries edited pixels in a
`correct`); `POST .../undo` and `POST .../forget` work as for boxes. The threshold slider and the region levels of
the review show only when `provides_scores` is true: for hard masks every region is Uncertain and the screen says so.

**Learning again on its own** (off by default, `.../auto-learn`) works as for boxes: it counts the new images marked
complete, starts at 10 of them and then every `every` new ones, and queues the training of the family, variant and
parameters of the newest version. It never makes a version current.

## Test families

`fake-instance` and `fake-semantic` are test families (hidden in the interface). Both keep the mean box of each
class, taken from the masks and polygons of the dataset view, and predict from a hash of the bytes of the image
and the seed, so the whole segmentation path (dataset view, prediction files, suggestions, card and measure)
runs without PyTorch. `fake-instance` writes `instances/<image id>.npz`: for every class `objects_per_class`
rectangles around its mean box, each with a near copy that the mask NMS of the core removes; with `score_by_fit`
the score is the overlap with the mean box. `fake-semantic` writes `regions/<image id>.npz`: a `grid` x `grid`
float16 grid with a high probability for a class inside its mean box and a low one elsewhere; its manifest
declares `provides_scores: true`. Both ask for polygons as mask files (`needs.rasterise`).

## Networks not included

Checked and left out. A network can return if its reason changes.

| Network | Source | Reason |
|---|---|---|
| SAM 3 | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | Weights are gated (licence click-through) [Fact]; already a decision in #221 and #244 |
| DINOv3-based families (EoMT-DINOv3, INSID3 weights) | [tue-mps on HF](https://huggingface.co/tue-mps) | Not a reason to leave them out: the official `facebook/dinov3-*` repos are gated (`manual`) but the timm copies are not (`gated: false`, licence `dinov3-license`, custom) [Fact]; the tue-mps DINOv3 EoMT checkpoints are MIT and ungated [Fact]. INSID3 stays in #247; the EoMT DINOv3 checkpoints wait for the backbone licence to be read and recorded [Verify] |
| Ultralytics YOLO-seg (YOLOv8 to YOLO26) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 or a paid licence [Fact]; stays in the "never integrated" list |
| Mask2Former | [facebookresearch/Mask2Former](https://github.com/facebookresearch/Mask2Former) | Little gain over `sem-finetune-eomt` / `ins-finetune-eomt`: EoMT reports up to 4x faster inference with ViT-L at similar accuracy [Fact, CVPR 2025]; HF checkpoints are tagged `license: other` (MIT code with third-party parts) [Verify] |
| OneFormer | [SHI-Labs/OneFormer](https://github.com/SHI-Labs/OneFormer) | Duplicate of EoMT (task-conditioned universal model, same outputs); MIT, ungated [Fact]; last push 2024-10 [Fact] |
| MaskDINO | [IDEA-Research/MaskDINO](https://github.com/IDEA-Research/MaskDINO) | Apache-2.0 but last push 2023-12 [Fact]; needs custom CUDA ops; no gain over EoMT or `ins-finetune-dfineseg` [Estimate] |
| RTMDet-Ins (MMDetection) | [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) | Apache-2.0 [Fact] but last push 2024-08 and the mmcv / mmengine stack is heavy to install; little gain over `ins-finetune-dfineseg` [Estimate, Verify] |
| SegNeXt (MMSegmentation) | [open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation) | Same toolchain cost; little gain over `sem-finetune-unet` and `sem-finetune-eomt` [Estimate, Verify] |
| UperNet + ConvNeXt | [openmmlab/upernet-convnext-tiny](https://huggingface.co/openmmlab/upernet-convnext-tiny) | MIT, ungated [Fact]; a plain supervised baseline covered by `sem-finetune-unet`; no new capability |
| PerSAM / PerSAM-F | [ZrrSkywalker/Personalize-SAM](https://github.com/ZrrSkywalker/Personalize-SAM) | MIT code [Fact]; duplicate of `ins-matching-ntt` and `sem-matching-sansa` (training-free one-shot on SAM); last push 2024-07 [Fact] |
| Grounded-Segment-Anything (v1) | [IDEA-Research/Grounded-Segment-Anything](https://github.com/IDEA-Research/Grounded-Segment-Anything) | Superseded by Grounded SAM 2, which `ins-prompt-groundedsam` uses [Fact] |
| Grounding DINO 1.5 / 1.6, DINO-X | [IDEA-Research](https://github.com/IDEA-Research) | Cloud-only: data would leave the machine [Fact, in the "never integrated" list] |
| YOLOv9-seg | [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) | GPL-3.0 in a 2026 comparison [Verify]; the licence is allowed as research only, but it duplicates `ins-finetune-yoloseg` (same speed class, less maintained) [Estimate] |
| VRP-SAM | [syp2ysy/VRP-SAM](https://github.com/syp2ysy/VRP-SAM) | MIT code [Fact], but the README publishes no trained weights (only dataset links) and needs training on PASCAL and COCO [Fact]; duplicate role of SegGPT and SANSA |
| APSeg | [arXiv 2406.08372](https://arxiv.org/abs/2406.08372) | No code repository found [Verify]; cannot be downloaded |
| MESAM | [tianyu-zou/MESAM](https://github.com/tianyu-zou/MESAM) | Apache-2.0 code [Fact], but the trained models are on Alipan (account) and it needs meta-training [Fact]; `sem-matching-sansa` covers SAM 2 few-shot |
| SegRAG | [boudiafA/SegRAG](https://github.com/boudiafA/SegRAG) | MIT code [Fact], but it needs gated SAM 3 weights [Fact, README] (its DINOv3 part would work with the timm copies) |
| FSSDINO | [hussni0997/fssdino](https://github.com/hussni0997/fssdino) | GitHub shows no licence file and the README names none [Fact]; its configs load the gated `facebook/dinov3-*` repo, which the timm copy could replace [Fact]; cross-domain few-shot on DeepGlobe, SUIM, ISIC and COCO [Fact]. Out until a licence is stated; FROST (#497), which has one, covers the training-free few-shot role on DINOv3 |
| Open-vocabulary generalized few-shot (2606.09474), Retrieve and Segment (2602.23339), SynPo (MICCAI 2025) | [arXiv 2606.09474](https://arxiv.org/abs/2606.09474), [arXiv 2602.23339](https://arxiv.org/abs/2602.23339), [MICCAI paper](https://papers.miccai.org/miccai-2025/paper/1376_paper.pdf) | No code or weights repository found for any of the three [Verify]; nothing to download |
| RMBG-2.0, RMBG-3.0 | [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) | Gated on Hugging Face (`gated: auto`, needs an account and acceptance) [Fact]; the non-commercial licence alone would be allowed |
| RMBG-1.4 | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | Ungated, non-commercial licence (allowed) [Fact], about 44 M parameters; a fixed background-removal model with no training recipe, so no new capability over `sem-finetune-birefnet` (lite is also about 44 M and trainable) [Estimate] |
| Florence-2 | [microsoft/Florence-2-base](https://huggingface.co/microsoft/Florence-2-base) | MIT, ungated [Fact] but a language-model decoder; overlaps Grounded SAM 2 and conflicts with the no-LLM decision [Verify] |
| HQ-SAM, MedSAM, MedSAM2, EfficientSAM, EdgeSAM | [HQ-SAM on HF](https://huggingface.co/syscv-community/sam-hq-vit-base), [MedSAM](https://huggingface.co/wanglab/medsam-vit-base), [MedSAM2](https://github.com/bowang-lab/MedSAM2) | Apache-2.0 and ungated for HQ-SAM and MedSAM [Fact], but they are click or box prompted helpers, so they belong to the interactive functionality (#244), not to a segmentation family |
| DETR panoptic | [facebook/detr-resnet-50-panoptic](https://huggingface.co/facebook/detr-resnet-50-panoptic) | Apache-2.0, ungated [Fact]; superseded by EoMT and Mask2Former-class models, no new capability |

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).
