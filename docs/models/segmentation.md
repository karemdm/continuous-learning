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
tolerance in pixels, at most 20); a mask in several parts gives one polygon per part. Without a tolerance, each
outline gets one by its size: 1% of the square root of its area, from 1 to 8 px, lowered step by step while the
polygon would fill less than 97% of the pixels (IoU) it was traced from. The result never crosses itself nor
touches its holes: where two pixels of a part meet only by a corner, the outline is cut off by a quarter of a
pixel there (the pixels it fills stay the same), and a tolerance that makes the outline cross is lowered too. The regions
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

Two limits come from the formats, and the result card of the export counts them (`counts.overlapping` and
`counts.multipart` in the result and in `manifest.json`, present only when above 0): the PNG of object ids keeps only
the later object where two overlap, so `overlapping` is the number of objects that lose pixels (COCO, CVAT XML and
the PNG per class keep them); YOLO-seg writes one line per part of a mask, so `multipart` is the number of masks that
come back as one object per part (COCO and CVAT XML keep a mask whole).

The masks an import paired with the images become labels once each pixel value is given a class: one object per
connected part of each value. As for boxes, some images teach and the rest can be kept
to measure; a reference is never shown in Label and never teaches. "Keep to measure" and "use as examples"
move polygons and masks between the label and the reference.

A polygon of the label becomes a mask with Convert to mask, and an accepted candidate of click-to-segment becomes
polygons, one per separate part (the server traces it, `POST .../ml/sam/outline`, simplified by its size as above;
Simplify changes it, docs/UX.md, 4.1).

Label draws and edits polygons with the polygon tool (holes with Cut, vertices snapped to other polygons and to
the border) in the same workspace as boxes, and paints masks with the brush and the eraser: a stroke makes or
extends one object. A painted mask is saved as a 1-bit
PNG at the size of the image, pixel for pixel what the screen shows; a very large image is painted on a reduced
working grid and scaled up with nearest neighbour when saved (docs/UX.md, 4.1). Images come in and go out through
Data.

## Class of each pixel (`sem-*`)

| Family id | Network | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `sem-memory-dense` | Logistic regression or one-layer MLP per patch on frozen DINOv2 patches; bilinear upsampling, optional edge refinement ([card](../../src/continuous_learning/ml/families/sem-memory-dense/README.md)) | Apache-2.0 | DINOv2 ViT-S/14, ViT-B/14 | good at 448 / good | 448 (32x32 patches), 672; patch label = mask fraction | yes (`model.onnx` + `model.json`, the patch grid) | proven (DINOv3 linear 47.0 ADE20k with S/16) | available |
| `sem-matching-patchknn` | k-NN of each patch against the labelled patches of the masks (a bank), on the same frozen DINOv2 patches; nothing is trained ([card](../../src/continuous_learning/ml/families/sem-matching-patchknn/README.md)) | Apache-2.0 | DINOv2 ViT-S/14, ViT-B/14 | good at 448 / good | 448, 672; patch label = mask fraction | no | proven (k-NN on DINOv2 patches) | available |
| `sem-matching-insid3` | Prototypes (the mean patch of each label) of the masks on frozen DINOv3 patches, in the style of INSID3; nothing is trained ([card](../../src/continuous_learning/ml/families/sem-matching-insid3/README.md)) | Apache-2.0 code, DINOv3 License (custom) weights | DINOv3 ViT-S/16 (ungated timm copy) | slow / good | 448 (28x28 patches), 672; patch label = mask fraction | no | experimental | available |
| `sem-matching-frost` | Each class against the rest by a von Mises-Fisher density ratio on frozen DINOv3 patches (debiased, whitened), smoothed with the colours of the image; nothing is trained ([card](../../src/continuous_learning/ml/families/sem-matching-frost/README.md)) | Apache-2.0 code, DINOv3 License (custom) weights | DINOv3 ViT-S/16, ViT-L/16 (ungated timm copies) | slow / good | 448 (28x28 patches), 672; patch label = mask fraction | no | practical | available |
| `sem-matching-gfsam` | GF-SAM style: a graph over the DINOv2 matches of a few of your masks picks the point prompts, SAM 2.1 cuts the region; nothing is trained ([card](../../src/continuous_learning/ml/families/sem-matching-gfsam/README.md)) | MIT code, Apache-2.0 weights | SAM 2.1 Hiera-S or Hiera-L with DINOv2 ViT-B/14 (the components) | no (requires a GPU) / good | 518 (37x37 patches) for DINOv2, 1024 for SAM; regions on a 256 x 256 grid | no | experimental | available |
| `sem-matching-matcher` | Matcher style: the patches of a few of your masks are matched one to one with those of a new image, both ways (DINOv2), sets of the matched points prompt SAM 2.1, and the masks closest to the examples are joined; nothing is trained ([card](../../src/continuous_learning/ml/families/sem-matching-matcher/README.md)) | BSD-2-Clause code for academic use (research only), Apache-2.0 weights | SAM 2.1 Hiera-S or Hiera-L with DINOv2 ViT-B/14 (the components) | no (requires a GPU) / good | 518 (37x37 patches) for DINOv2, 1024 for SAM; regions on a 256 x 256 grid | no | experimental | available |
| `sem-matching-sansa` | SANSA: SAM 2 Large with small trained adapters reads the support images with their masks as the memory frames of a video and follows the same kind of region on the new image; nothing is trained ([card](../../src/continuous_learning/ml/families/sem-matching-sansa/README.md)) | MIT code and adapters, Apache-2.0 SAM 2 | SAM 2 Hiera-L (`facebook/sam2-hiera-large`, 0.9 GB) + the universal adapters (105 MB) | no / good | 640 squashed, 1024 inside SAM 2 | no | experimental | available |
| `sem-matching-seggpt` | SegGPT, a network that paints the region of an example on a new image: the support images with their masks are the prompt, one pass of the network per class, shot and image; nothing is trained ([card](../../src/continuous_learning/ml/families/sem-matching-seggpt/README.md)) | MIT code, Apache-2.0 weights | SegGPT ViT-L/16 (`BAAI/seggpt-vit-large`, 1.5 GB) | slow / good | 448 squashed; the prompt is the whole image and mask | no | practical | available |
| `sem-finetune-unet` | U-Net (`segmentation_models_pytorch`) fine-tuned on all your masks, cross entropy plus Dice ([card](../../src/continuous_learning/ml/families/sem-finetune-unet/README.md)) | MIT code, Apache-2.0 encoder weights | ResNet-18, ResNet-34, EfficientNet-B0 | slow / good | 256 to 640 stretched, or tiles of 256 to 512 at the scale of the image | yes (`model.onnx` + `model.json`, the background plane first) | experimental | available |
| `sem-finetune-segformer` | SegFormer (`transformers`), a Mix Transformer encoder with an MLP decoder pretrained on ADE20K, fine-tuned on all your masks with a new class head, cross entropy plus Dice ([card](../../src/continuous_learning/ml/families/sem-finetune-segformer/README.md)) | NVIDIA Source Code License (research only), code and weights | SegFormer-B0, B1, B2 (`nvidia/segformer-b*-finetuned-ade-512-512`) | slow / good | 256 to 640 stretched, or tiles of 256 to 512 at the scale of the image | yes (`model.onnx` + `model.json`, the background plane first) | experimental | available |

Parameters: `variant`, `resolution` (448 default, 672 on GPU for small findings), `head` (`logistic`, `mlp`),
`patch_label_threshold`, `refine_edges`; `sem-matching-patchknn`: `k`, `bank_size` instead of `head`; `sem-matching-insid3`: no `head`; `sem-matching-sansa`: `shots` (1 to 5); `sem-matching-seggpt`: `shots` (1 to 4), `ensemble`; `sem-matching-frost`: `anchor_size` instead of `head`, no `refine_edges`; `sem-matching-gfsam`: the variant, `shots` (1 to 5), `max_points`, `region_threshold`; `sem-matching-matcher`: the variant, `shots` (1 to 5), `merge`, `merge_threshold`, `region_threshold`; fine-tune (`sem-finetune-unet`, `sem-finetune-segformer`): `variant` (the encoder, or the SegFormer size), `epochs`, `learning_rate`, `batch_size`, `resolution`, `tile_size`, `patience`.

**Recommended**: GPU `sem-memory-dense` ViT-B/14 at 448 px (672 for small findings); CPU `sem-memory-dense` ViT-S/14
at 448 px. Fine-tuning (`sem-finetune-unet`) recommended on GPU from about 50 images with masks;
`sem-finetune-segformer` is its alternative for compact regions (see [U-Net or SegFormer](#u-net-or-segformer)).

**Continual learning**: patches of new masks join the training set and the head is refitted; patch grids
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

**Export.** `POST .../models/{n}/export` (Models > Versions, "Export to ONNX") writes a version as one ONNX graph
(opset 17): the DINOv2 backbone of its variant followed by the head kept in `models/m<N>/weights/head.npz`.
`model.onnx` takes `image`, float32 `(N, 3, size, size)` after the squash resize to `resolution` and the mean and std
of DINOv2, and gives `probs`, float32 `(N, classes, h, w)`, the probability of each class on the patch grid (the
background left out) with the same steps as the worker: the patch tokens rounded to half precision, the
standardisation, the layers, the softmax and the remap that moves the threshold of each class to 0.5. `model.json`
holds the classes in the order of the planes, the preprocessing, how the application stretches the planes (bilinear,
pixel centres aligned) and gives each pixel a class (`region_threshold`, `class_thresholds`), the check and the card.
The edge refinement of `refine_edges` is not in the graph. A test compares the output of the file with the NumPy head
of the worker on random weights.

A version of `sem-finetune-unet` or `sem-finetune-segformer` exports the same way (the same button, folder and check): its worker writes the
fine-tuned U-Net or SegFormer of the version (`models/m<N>/weights/`; the SegFormer with the stretch of its quarter-side logits to the input) with the softmax as one ONNX graph (opset 17). `model.onnx`
takes `image`, float32 `(N, 3, size, size)` after the mean and std of the encoder, and gives `probs`, float32
`(N, classes + 1, size, size)`: plane 0 is the background and plane `i + 1` the class `i` of `model.json`, on the
pixels of the input. With `tile_size` 0 the image is squashed to `resolution` (bilinear); with a tile size `size` is
the tile and the image keeps its scale: `model.json` gives, under `tiles`, how the application slides the windows
(their step, the padding of a small image, the average where they overlap, and the longest side an image is brought
down to). Its `postprocessing` says that the application leaves the background plane out and reads the planes of the
classes as it reads those of a dense head (stretched to the image, `region_threshold`). When ONNX Runtime is
installed the worker compares the file with PyTorch; a test does it on a small U-Net and a tiny SegFormer with random weights.

A version of `ins-finetune-rfdetr` or `ins-finetune-maskrcnn` exports the same way too (opset 17). The file of
RF-DETR takes `image`, float32 `(N, 3, size, size)` after the squash resize and the mean and std of the network, and
gives `scores` `(N, queries, classes)`, `boxes` `(N, queries, 4)` (relative `cx, cy, w, h`) and `masks`
`(N, queries, grid, grid)`, the mask logits of each query on a grid of the input side over 4. The file of Mask R-CNN
is the whole network as it predicts: it takes one image, float32 `(3, height, width)` in 0 to 1 at any size (the
network brings its short side to `resolution` inside), and gives `scores`, `labels` (label `l` is the class `l - 1`),
`boxes` in pixels and `masks` `(objects, height, width)`, the probabilities already pasted on the image. Under
`postprocessing`, `model.json` says how the application pastes and thresholds the masks (the logits stretched
bilinear to the image and kept above 0; the pasted probabilities kept from `mask_threshold`), with
`score_threshold`, `nms_iou` and the score from which a mask is *Likely*. The worker compares every output with
PyTorch in ONNX Runtime; a test does it on both networks with random weights. The other families of polygons and
masks (those that find by example, match or derive) answer `family_not_exportable`, and Models > Versions does not
offer them the button.

### The family `sem-matching-patchknn` (available)

The training-free alternative to the dense head, on the same DINOv2 patch grid, patch labels and patch cache. The
labelled patches of the support are L2-normalised and kept as a bank (`bank.npz`); each patch of a new image takes
the vote of its `k` most similar bank patches (cosine similarity), each label weighted by the inverse of its share
of the patches. When the support has more patches than `bank_size`, or than the memory ceiling allows, a stratified
sample stays (every label gets the same room; a small class keeps all its patches), the same for a seed. The
threshold of each class is chosen on the support only, with a bank built without each fold of images, and the
probabilities are remapped so it falls at 0.5, as in the dense head; it gives the same `region_probs`, so a version
can be compared with `sem-memory-dense` on the same images. Every new mask joins the bank on the next learning. Method,
variants and limits: the [card](../../src/continuous_learning/ml/families/sem-matching-patchknn/README.md).

### The family `sem-matching-insid3` (available, experimental)

A second training-free alternative, on DINOv3 patches (16 pixels, ViT-S/16) with the same patch labels, patch cache,
thresholds and `region_probs` as `sem-memory-dense`. After removing the mean token of the support, each label keeps
the mean of its patches (a prototype) and each patch of a new image takes a softmax over its distances to the
prototypes; no weight is fitted. It is an own, simpler implementation of the idea of INSID3 (training-free in-context
segmentation on frozen DINOv3), not the method of the paper step by step. The weights are the ungated timm copy of
DINOv3, under the DINOv3 License (custom, accepted for this non-commercial tool and recorded in the card as
`dinov3-license`); the family is never the recommended one and is slow on CPU. Compare it with `sem-memory-dense` on
the same images in Evaluate. Method and limits: the
[card](../../src/continuous_learning/ml/families/sem-matching-insid3/README.md).

### The family `sem-matching-frost` (available)

A third training-free alternative on DINOv3 patches, with the same patch labels, patch cache and `region_probs` as
`sem-memory-dense`. Each class is compared with everything else: the tokens are put on the unit sphere, the
directions that only carry position are projected out, a within-class covariance whitens them, and a von
Mises-Fisher kernel density estimate of the class and of the rest gives each patch the log of their ratio (above
zero it is the class); the bandwidth is the one with the best leave-one-out margin on the support, and the ratio is
smoothed over the grid with the similarity of tokens and colours. It is an own, simpler version of the FROST method
(no flip augmentation of the support, no candidate gate), and it uses 448 or 672 px instead of the 1024 px of the
paper, so what it gives is not the result of the paper. The weights are the ungated timm copies of DINOv3 under the
DINOv3 License (custom, recorded in the card as `dinov3-license`); ViT-S/16 is the CPU default and ViT-L/16 the one
for a GPU. It is the recommended family for regions on CPU and on an Apple GPU, because on the images it was measured on it did a little better than the other training-free families; compare it with `sem-memory-dense` and `sem-matching-patchknn` on
the same images in Evaluate. Method and limits: the [card](../../src/continuous_learning/ml/families/sem-matching-frost/README.md).

### The family `sem-matching-gfsam` (available, experimental)

A training-free alternative that cuts regions with SAM 2.1 instead of voting patches: each class shows `shots`
support images with their masks (chosen as for SegGPT), DINOv2 compares every patch of a new image with the patches
inside and outside those masks, and the best positive patches (at most `max_points`) become point prompts. SAM 2.1
decodes one mask per point; a graph links the points whose masks cover each other, the masks of each group join while
they add mostly positive patches, and a point stays only when its own group is the closest. The union of the masks
that pass is the region of the class, written as `region_probs` on a 256 x 256 grid: above 0.5 inside the region
(by the mean similarity of its masks to the shots), below 0.5 outside. Each class is found on its own, so the time
per image grows with the number of classes. It is an own port of GF-SAM (Zhang et al., NeurIPS 2024, MIT), on the
SAM 2.1 and DINOv2 ViT-B/14 components instead of SAM ViT-H and DINOv2 ViT-L, so its results are not those of the
paper. It needs a GPU: without one it is listed with "Requires a GPU" and the server refuses it
(`family_device_not_supported`). Method and limits: the
[card](../../src/continuous_learning/ml/families/sem-matching-gfsam/README.md).

### The family `sem-matching-matcher` (available, experimental, research only)

The same worker, shots and outputs as `sem-matching-gfsam`, with the prompts of Matcher (Liu et al., ICLR 2024):
the patches inside the masks of the shots are assigned one to one to the patches of a new image (Hungarian, on the
DINOv2 similarity), a match stays when the query patch is assigned back inside a mask, the matched points are
grouped into 8 centres, and every set of 4 to 6 centres is one prompt of SAM 2.1. Each mask scores 1 minus the
earth mover's distance between the patches of the shots and the patches under it, and the `merge` best masks above
`merge_threshold` times the best are joined into the region of the class. The centres and prompts are drawn from a
generator seeded by the seed, the class and the image, so a run gives the same regions again. The code of the
method is for academic use (2-clause BSD; commercial use needs the authors), so the family is research only and the
model picker marks it so. It is an own port on the SAM 2.1 and DINOv2 ViT-B/14 components, with an approximate
(Sinkhorn) distance, so its results are not those of the paper. It needs a GPU, as `sem-matching-gfsam`. Method
and limits: the [card](../../src/continuous_learning/ml/families/sem-matching-matcher/README.md).

### The family `sem-matching-sansa` (available, experimental)

A second in-context alternative, on SAM 2 instead of a painting network. SANSA (NeurIPS 2025) adds small adapters to
the last two stages of the image encoder of SAM 2 Large so that its features carry what kind of region a pixel is,
and then uses the video memory of SAM 2: each support image of a class becomes a memory frame with its mask, and a
new image is segmented as the next frame. Nothing is trained here: the adapters are the released universal
checkpoint. The artefact is the set of prompts (`prompts.npz`), `shots` images per class chosen as for SegGPT; each
example is encoded once and its memory kept, so a new image costs one pass of the encoder and, per class, the memory
attention and the mask decoder. The probability of a pixel is the sigmoid of the mask logits, written as
`region_probs` on a 160 x 160 grid; the levels come from the validation images and the support images painted
without themselves. The network is the `sam2` package with the SAM 2 (not 2.1) Large checkpoint the adapters were
trained on (component `sam2`, Apache-2.0) and the adapters from the release of the SANSA repository (component
`sansa`, MIT), both pinned by SHA-256; the extra is `sam`. It runs only on a CUDA GPU (the server refuses it
without one with `family_requires_gpu`). Method and limits: the
[card](../../src/continuous_learning/ml/families/sem-matching-sansa/README.md).

Measured through the application on **synthetic images only**, so the numbers compare the families with each
other and say nothing about natural images: 150 generated pictures of 384 x 288 pixels with two classes told
apart by texture alone (stripes, dots; random colours) among flat distractor shapes; 10 images (21 regions)
labelled to learn and 140 kept as reference; mIoU with its 95 % bootstrap interval as the version card shows it.

| Family | Examples per class | mIoU (95 % interval) |
|---|---|---|
| `sem-memory-dense` (DINOv2 ViT-B/14) | all 10 images | 0.856 (0.841-0.871) |
| `sem-matching-seggpt` | 4 | 0.696 (0.639-0.752) |
| `sem-matching-sansa` | 1 (default) | 0.661 (0.608-0.715) |
| `sem-matching-sansa` | 5 | 0.532 (0.468-0.595) |
| `sem-matching-seggpt` | 1 (default) | 0.504 (0.446-0.560) |

With one example SANSA is ahead of SegGPT; with more examples SegGPT gains and SANSA loses, probably because the memory
of SAM 2 mixes examples whose colours differ. The dense head, which learns from every labelled image, is ahead
of both on this data.

### The family `sem-matching-seggpt` (available)

An in-context alternative that needs no feature grid: SegGPT (BAAI) is shown a few support images with their painted
masks and paints the same kind of region on a new image. Nothing is trained and no head is fitted; the artefact is the
set of prompts (`prompts.npz`), `shots` images per class (the one with the largest region first, then the ones most
unlike it), so every new mask can change the prompts on the next learning. The network paints a binary mask per pass,
so a class costs one pass per shot and image; the probability of a pixel is how white the network painted it, written
as `region_probs` on a 224 x 224 grid, which the core stretches to the image. The levels come from those scores on the
validation images and on the support images, each painted with the prompts chosen as if it were not in the support.
The architecture is the `transformers` implementation and the weights are
the pinned checkpoint of `BAAI/seggpt-vit-large` (Apache-2.0, not gated); the extra is `seggpt`. Fine detail is limited
at 448 px. It is the recommended family for regions on a CUDA GPU, because on the images it was measured on it did clearly better than the other families; compare it with `sem-matching-patchknn` on the same images in
Evaluate. Method and limits: the [card](../../src/continuous_learning/ml/families/sem-matching-seggpt/README.md).

## Separate objects (`ins-*`)

| Family id | Network | Licence | Variants and weights | CPU / GPU | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|
| `ins-matching-ntt` | SAM 2.1 automatic masks + DINOv2 exemplar matching, masks kept ([card](../../src/continuous_learning/ml/families/ins-matching-ntt/README.md)) | Apache-2.0 | SAM 2.1 Hiera-T, S, B+, L with DINOv2 ViT-S/14 or ViT-B/14 | batch (tiny + ViT-S) / good | not applicable (no weights of its own) | practical | available |
| `ins-derived-boxsam` | No new network: each box of the current detection version is a SAM 2.1 box prompt ([card](../../src/continuous_learning/ml/families/ins-derived-boxsam/README.md)) | Apache-2.0 plus the licence of the detector (inherited into the card) | SAM 2.1 Hiera-T, S, B+, L | batch (tiny) / good | not applicable (no weights of its own) | practical | available |
| `ins-finetune-maskrcnn` | Mask R-CNN ResNet-50 FPN (torchvision) with new box and mask heads, fine-tuned on all your objects ([card](../../src/continuous_learning/ml/families/ins-finetune-maskrcnn/README.md)) | BSD-3-Clause code; the COCO weights terms are not stated [Verify] | Mask R-CNN ResNet-50 FPN (COCO) | slow / good | none (documented in the card) | experimental | available |
| `ins-finetune-rfdetr` | RF-DETR instance segmentation head, fine-tuned on the masks ([card](../../src/continuous_learning/ml/families/ins-finetune-rfdetr/README.md)) | Apache-2.0 code and weights | Seg Nano, Small, Medium, Large (`Roboflow/rf-detr-seg-*`, pinned); XL and 2XL are left out (another licence) | slow / good | none | experimental | available |

SAM alone does not tell classes apart in few-shot segmentation (FSSDINO [Fact]); class identity always comes from
the DINOv2 matching or the detector.

**Recommended**: GPU under 30 instances per class `ins-matching-ntt`, from 30 `ins-derived-boxsam` on top of
`det-finetune-rfdetr`; CPU `ins-derived-boxsam` with SAM 2.1 tiny as a background job.

### The family `ins-matching-ntt` (available)

The method of `det-matching-ntt` (detection by example) with the masks kept: every mask or polygon a person drew
is an exemplar (its pixels are pooled on the DINOv2 patches), SAM 2.1 cuts the regions of each image and the mask
of every region that matches a class is a suggestion. The exemplar set grows with each mask and nothing is
trained. Parameters: `points_per_side`, `top_k_exemplars`, `score_threshold`, `nms_iou`. Method and limits: the
[card](../../src/continuous_learning/ml/families/ins-matching-ntt/README.md).

### The family `ins-derived-boxsam` (available)

The boxes of the current detection version become instance masks: SAM 2.1 decodes each box as a prompt and the
mask that stays mostly inside its box and has the best predicted IoU is kept (the box itself when SAM fails). The
class is always the one of the detector, matched to the classes of the segmentation type by name. Parameters:
the SAM variant, `score_threshold`, `min_area` and `nms_iou`. The card records the source detection version, its
family and its licences, and shows mask mAP50 with its interval and n on the reference masks. It cannot run
without a current detection version (the picker says so), and a new current detection version marks the version
out of date. Method and limits: the
[card](../../src/continuous_learning/ml/families/ins-derived-boxsam/README.md).

### The family `ins-finetune-rfdetr` (available, experimental)

RF-DETR with its instance segmentation head, fine-tuned on every mask a person drew, corrected or confirmed: each
object is a training target with its mask and the box around it, and the network predicts, for each of its queries,
a class, a score and a mask. It runs on the detector training of the detection family (the same split, plan, warm
start, early stop and weights files); the epoch is picked on the mask mAP50 of the validation images. Parameters:
the variant, `epochs`, `batch_size`, `learning_rate`, `freeze_backbone`, `resolution`, `patience`,
`score_threshold`, `nms_iou`. It exports to ONNX (see Export above). Shown under "More families"; compare it with `ins-derived-boxsam`
and `ins-matching-ntt` on the same images in Evaluate. Only the Apache-2.0 checkpoints are in the catalogue.
Method and limits: the [card](../../src/continuous_learning/ml/families/ins-finetune-rfdetr/README.md).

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
its pixels overlap the union of the objects of the class by IoU 0.5); every other suggestion is *Uncertain*. A family
by example trains nothing, so it can also score each image it learned from leaving that image out (`ins-matching-ntt`
writes them under `support.instances/`, the same way as the support images of detection by example). The region
families by example write them under `support.regions/`, for the support images marked complete or with a class
marked absent (the only ones a guess is counted on), with no cap on how many, as for `ins-matching-ntt`: the patches
of the image do not vote in the bank of `sem-matching-patchknn`, `sem-matching-gfsam` and `sem-matching-matcher` take their shots as if it were not in the support, `sem-matching-insid3` builds its mean token and its
prototypes again from the other images, `sem-matching-frost` takes the anchors of the image out of both densities,
and `sem-matching-seggpt` paints the image with the prompts chosen as if it were not in the support; a class that
only this image shows scores 0 on it. What a family chose on the whole support stays: the thresholds of patchknn and
insid3, the sample of the support kept by patchknn and frost, the weights of the labels of patchknn, and the
whitener and the bandwidth of frost. The core counts these files with the validation images, and a file of an image
that is neither is refused. When the levels have too few answers, the card says how many more marked images they
need. A
rejected suggestion is kept, and a later guess of the same class that overlaps it by IoU 0.5 is left out until the
rejection is forgotten. A rejection never becomes a negative example: teaching the patches of the rejected regions as
the background of the next version was replayed offline (`tools/eval/segmentation/rejections.py`, a simulated reviewer who
rejects the wrong regions, with and without careless rejections of right ones) and it did not raise the mIoU on the
images kept apart steadily: on people it lowered it, because a rejected region often holds part of a right one, and on
surface defects it either left more wrong regions or left fewer with a gain that was not steady across seeds; so a
rejection only hides its region.

**One suggestion per area.** A version writes one suggestion per connected part of each mask (two pixels that
share an edge are in the same part), so two separate areas are two suggestions with their own boxes. Parts under a
thousandth of the image are left out as specks, except the largest part of a mask. A part of an object keeps the
score of the object; a part of a region gets the mean probability under its own pixels.

**Review.** A person answers one suggestion at a time, as for boxes. *Accept* adds the suggestion to the label as
`confirmed` (`accepted_batch` for "Accept Likely in this image", which answers several suggestions in one write);
*Correct* adds it as `corrected` with another class, with pixels the person edited, or both; *Reject* keeps it in
`rejected_suggestions` and never makes a label. A mask becomes one object; a region is answered as one unit
and becomes one object per connected part (two pixels that share an edge are in the same part). Each object is a
polygon traced from the pixels (tolerance by its size as above, holes kept), so its vertices can be edited like those of a polygon a
person drew; a part with too many vertices or holes for a polygon stays a mask. When the person
edited the pixels, a tiny piece the eraser cut off a larger part (under a thousandth of the image) is dropped, not saved as an
object; when only such pieces are left, nothing is left and the answer is refused (`shape_degenerate`). Every object
keeps `from` (model, run, level, class, score, the suggestion and its PNG), so *Undo* gives the suggestion back as
the model made it, even when the pixels were edited. A class marked "not here" on the image refuses an object of its
class (`absent_has_shapes`), and an answer to a suggestion that a newer version replaced is refused
(`suggestion_changed`) with nothing written. *Forget* on a class takes back its rejected masks and regions.

**Checks.** Each training also predicts the images marked complete with no object and the images with no object
and a class marked "not here", as detection does. A mask or region that contradicts the mark (any class on an image
marked complete, or the class marked absent) becomes a suggestion with `check: true`, and the review shows the note
of the checks. *Accept* or *Correct* takes the mark off (complete, or the absent class) and adds the object; *Reject*
keeps the mark; *Undo* puts the mark back. An image with other suggestions, and an image where a person already
rejected a check of the same version, are not flagged again. The card counts the images checked and the images
whose prediction contradicts their mark (`checked`: `images`, `found`); a version that is not current, and an image
skipped by the rules above, count in `found` without being flagged.

On the Label screen the suggestions of the image are drawn as a translucent fill in the colour of the class inside a dashed box (long dash Likely, short dash Uncertain), with a tag that names the class and the level in words. Enter or A accepts, E then a digit corrects the class, X rejects, Tab walks them, Ctrl+Z undoes, and Shift+A accepts every suggestion the slider shows, Likely or Uncertain, after asking once. The level toggles and the slider of the bar show only for a version that gives scores (a version of objects, or of regions with `provides_scores: true`); for hard masks the bar says that every suggestion is Uncertain. When the suggestions of the image come from another version than the one named in the header (an image partly reviewed before a newer version), the bar names their version, and the slider and the note follow it.

In *Correct* (E) the person can also fix the pixels of the selected suggestion. The strip shows Brush and Eraser, the size of the brush in pixels of the image and Restore. A drag paints (or erases) on the suggestion, also outside its dashed box, the right mouse button erases, R picks the brush, Shift+E the eraser, [ and ] change the size, and Ctrl+Z takes strokes back one by one (up to 30 per suggestion). The pixels are painted on a grid of at most 1024 pixels on the long side, so a large image shows the quiet note "Painting at reduced detail; saved at full size". Enter or Accept sends the pixels as `png` with a `correct`, and the object is saved as `corrected` (with `class_id` too when another class was picked); Restore, and Esc, give the pixels back as the model made them. A suggestion with no pixel left, or only a crumb of it (under a thousandth of the image), cannot be accepted: paint some, restore it or reject it. Undo gives the suggestion back as the model made it.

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
area, score and level, never pixels), `rejected_masks` and `provides_scores` of the version that wrote them (always true for a version of objects);
`GET .../suggestions/{image id}/masks/{suggestion id}.png` gives the pixels of one suggestion (an image kept to
measure that nobody has seen gives none); `POST .../review` answers one or several suggestions in one write (`ops`
with `accept`, `correct` or `reject`; `png`, a base64 PNG of the size of the image, carries edited pixels in a
`correct`); `POST .../undo` and `POST .../forget` work as for boxes. The threshold slider and the region levels of
the review show only when `provides_scores` is true: for hard masks every region is Uncertain and the screen says so.

A whole scope (the project, a task or a job) is reviewed as for boxes. `GET .../suggestions/summary` counts the
suggested masks and regions and the images per level and gives the `thresholds` of the slider, score cutoffs placed
by rank of the scores of the scope, so each step adds a similar number of suggestions and the place is kept per
project; it also says whether the version that suggested gives real scores (`provides_scores`). `GET
.../suggestions/sample` draws a seeded sample of masks and regions (`masks`), drawn at random from the level, and `GET
.../suggestions/bound` gives the error bound of a checked sample. `POST .../suggestions/accept-likely` queues the
light job `mask_accept_likely`, which accepts every Likely mask and region of the scope as `accepted_batch` (a
region becomes one polygon per connected part); they stay as reviewed and are never examples, so
`use_as_example` is refused. One image is one write, and an image that cannot be written is skipped and listed with
its reason. On the Label screen the button "Accept all Likely (whole task)..." of the bar opens the dialog: the
counts, a sample of crops with the pixels tinted over the image to mark right or wrong, and the sentence on how
rare the wrong ones may still be.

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

**Coverage.** Semantic regions use ten families (DINOv2 dense head and k-NN, INSID3 and FROST on DINOv3, GF-SAM, Matcher, SANSA, SegGPT, a fine-tuned U-Net and a fine-tuned SegFormer) and separate objects use four (SAM 2.1 matching, boxes to SAM 2.1 masks, RF-DETR segmentation and Mask R-CNN). Left out: gated or cloud-only weights, academic-only licences, click or box helpers that belong to [interactive](interactive.md), and universal segmenters that duplicate the fine-tuned families. Panoptic output is not offered; see Possible future tasks in [README.md](README.md#6-possible-future-tasks).

Checked and left out. A network can return if its reason changes.

| Network | Source | Reason |
|---|---|---|
| SINE | [aim-uofa/SINE](https://github.com/aim-uofa/SINE) | Built and measured, then removed (the academic-only licence, BSD-2 academic in the README and CC BY-NC-ND 4.0 on arXiv, is recorded and is not the reason) [Fact]; one 1.3 GB DINOv2-L checkpoint, only on Google Drive, which can refuse large downloads by quota [Fact]; measured through the application on Penn-Fudan, mIoU 0.749 / 0.759 / 0.762 with 1 / 5 / 20 labelled images, below SANSA (0.795 / 0.808 / 0.807) and SegGPT (0.767 / 0.796 / 0.833), and 0.138 on synthetic textures [Fact, measured]; its instance output, the one thing the other families lack, was not built [Fact] |
| SAM 3 | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | Weights are gated (licence click-through) [Fact]; left out for the same reason as in [interactive.md](interactive.md#networks-not-included) |
| DINOv3-based families (EoMT-DINOv3, INSID3 weights) | [tue-mps on HF](https://huggingface.co/tue-mps) | Not a reason to leave them out: the official `facebook/dinov3-*` repos are gated (`manual`) but the timm copies are not (`gated: false`, licence `dinov3-license`, custom) [Fact]; the tue-mps DINOv3 EoMT checkpoints are MIT and ungated [Fact]. INSID3 (`sem-matching-insid3`) uses them; the EoMT DINOv3 checkpoints wait for the backbone licence to be read and recorded [Verify] |
| Ultralytics YOLO-seg (YOLOv8 to YOLO26) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 or a paid licence [Fact]; stays in the "never integrated" list |
| Mask2Former | [facebookresearch/Mask2Former](https://github.com/facebookresearch/Mask2Former) | Little gain over EoMT (own row below): EoMT reports up to 4x faster inference with ViT-L at similar accuracy [Fact, CVPR 2025]; HF checkpoints are tagged `license: other` (MIT code with third-party parts) [Verify] |
| OneFormer | [SHI-Labs/OneFormer](https://github.com/SHI-Labs/OneFormer) | Duplicate of EoMT (task-conditioned universal model, same outputs); MIT, ungated [Fact]; last push 2024-10 [Fact] |
| MaskDINO | [IDEA-Research/MaskDINO](https://github.com/IDEA-Research/MaskDINO) | Apache-2.0 but last push 2023-12 [Fact]; needs custom CUDA ops; no gain over EoMT or `ins-finetune-rfdetr` [Estimate] |
| RTMDet-Ins (MMDetection) | [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) | Apache-2.0 [Fact] but last push 2024-08 and the mmcv / mmengine stack is heavy to install; little gain over `ins-finetune-rfdetr` and `ins-finetune-maskrcnn` [Estimate, Verify] |
| SegNeXt (MMSegmentation) | [open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation) | Same toolchain cost; little gain over `sem-finetune-unet` [Estimate, Verify] |
| UperNet + ConvNeXt | [openmmlab/upernet-convnext-tiny](https://huggingface.co/openmmlab/upernet-convnext-tiny) | MIT, ungated [Fact]; a plain supervised baseline covered by `sem-finetune-unet`; no new capability |
| PerSAM / PerSAM-F | [ZrrSkywalker/Personalize-SAM](https://github.com/ZrrSkywalker/Personalize-SAM) | MIT code [Fact]; duplicate of `ins-matching-ntt` and `sem-matching-sansa` (training-free one-shot on SAM); last push 2024-07 [Fact] |
| Grounded-Segment-Anything (v1) | [IDEA-Research/Grounded-Segment-Anything](https://github.com/IDEA-Research/Grounded-Segment-Anything) | Superseded by Grounded SAM 2, which is itself left out (own row below) [Fact] |
| Grounding DINO 1.5 / 1.6, DINO-X | [IDEA-Research](https://github.com/IDEA-Research) | Cloud-only: data would leave the machine [Fact, in the "never integrated" list] |
| YOLOv9-seg | [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) | GPL-3.0 in a 2026 comparison [Verify]; the licence is allowed as research only, but it duplicates the fine-tuned instance families kept (`ins-finetune-rfdetr`, `ins-finetune-maskrcnn`) [Estimate] |
| VRP-SAM | [syp2ysy/VRP-SAM](https://github.com/syp2ysy/VRP-SAM) | MIT code [Fact], but the README publishes no trained weights (only dataset links) and needs training on PASCAL and COCO [Fact]; duplicate role of SegGPT and SANSA |
| APSeg | [arXiv 2406.08372](https://arxiv.org/abs/2406.08372) | No code repository found [Verify]; cannot be downloaded |
| MESAM | [tianyu-zou/MESAM](https://github.com/tianyu-zou/MESAM) | Apache-2.0 code [Fact], but the trained models are on Alipan (account) and it needs meta-training [Fact]; `sem-matching-sansa` covers SAM 2 few-shot |
| SegRAG | [boudiafA/SegRAG](https://github.com/boudiafA/SegRAG) | MIT code [Fact], but it needs gated SAM 3 weights [Fact, README] (its DINOv3 part would work with the timm copies) |
| FSSDINO | [hussni0997/fssdino](https://github.com/hussni0997/fssdino) | GitHub shows no licence file and the README names none [Fact]; its configs load the gated `facebook/dinov3-*` repo, which the timm copy could replace [Fact]; cross-domain few-shot on DeepGlobe, SUIM, ISIC and COCO [Fact]. Out until a licence is stated; `sem-matching-frost`, which has one, covers the training-free few-shot role on DINOv3 |
| Open-vocabulary generalized few-shot (2606.09474), Retrieve and Segment (2602.23339), SynPo (MICCAI 2025) | [arXiv 2606.09474](https://arxiv.org/abs/2606.09474), [arXiv 2602.23339](https://arxiv.org/abs/2602.23339), [MICCAI paper](https://papers.miccai.org/miccai-2025/paper/1376_paper.pdf) | No code or weights repository found for any of the three [Verify]; nothing to download |
| RMBG-2.0, RMBG-3.0 | [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) | Gated on Hugging Face (`gated: auto`, needs an account and acceptance) [Fact]; the non-commercial licence alone would be allowed |
| RMBG-1.4 | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | Ungated, non-commercial licence (allowed) [Fact], about 44 M parameters; a fixed background-removal model with no training recipe, so no new capability over `sem-finetune-unet` [Estimate] |
| Florence-2 | [microsoft/Florence-2-base](https://huggingface.co/microsoft/Florence-2-base) | MIT, ungated [Fact] but a language-model decoder; overlaps Grounded SAM 2 and conflicts with the no-LLM decision [Verify] |
| HQ-SAM, MedSAM, MedSAM2, EfficientSAM, EdgeSAM | [HQ-SAM on HF](https://huggingface.co/syscv-community/sam-hq-vit-base), [MedSAM](https://huggingface.co/wanglab/medsam-vit-base), [MedSAM2](https://github.com/bowang-lab/MedSAM2) | Apache-2.0 and ungated for HQ-SAM and MedSAM [Fact], but they are click or box prompted helpers, so they belong to the interactive functionality (see interactive.md), not to a segmentation family |
| DETR panoptic | [facebook/detr-resnet-50-panoptic](https://huggingface.co/facebook/detr-resnet-50-panoptic) | Apache-2.0, ungated [Fact]; superseded by EoMT and Mask2Former-class models, no new capability |
| EoMT (DINOv2 or DINOv3 ViT as segmenter) | [tue-mps/eomt](https://github.com/tue-mps/eomt) | MIT code [Fact, repository page]; semantic, instance and panoptic output on one backbone [Fact]; the checkpoint card of `tue-mps/coco_panoptic_eomt_large_640` lists MIT, and the cards of other checkpoints were not read [Fact]. Overlaps the fine-tuned segmenters kept (`sem-finetune-unet`, `ins-finetune-maskrcnn`, `ins-finetune-rfdetr`); first candidate if panoptic output is added (see Possible future tasks in [README.md](README.md)) |
| BiRefNet | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | MIT code; the README states no separate weights licence [Fact]. A thin-structure foreground segmenter with one fixed task, so no new capability over `sem-finetune-unet` [Estimate] |
| nnU-Net | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) | Apache-2.0 code; no pretrained weights licence stated [Fact]. Self-configuring medical and microscopy segmenter, trained from scratch per dataset; overlaps `sem-finetune-unet` |
| CLIPSeg | [CIDAS/clipseg-rd64-refined](https://huggingface.co/CIDAS/clipseg-rd64-refined) | Apache-2.0 on the model card [Fact]. Needs a text or one-shot prompt, and the concepts this app learns have no common name; `sem-matching-seggpt` and `sem-matching-sansa` learn from masks instead |
| SEEM / X-Decoder | [UX-Decoder/Segment-Everything-Everywhere-All-At-Once](https://github.com/UX-Decoder/Segment-Everything-Everywhere-All-At-Once) | Apache-2.0 code; checkpoints on Hugging Face with no terms stated on the repository page [Fact]. Open-vocabulary and prompt-driven; same reason as CLIPSeg |
| Grounded SAM 2 | [IDEA-Research/Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2) | Apache-2.0 plus BSD-3-Clause and further licence files for SAM 2, Grounding DINO and cctorch [Fact]; checkpoint terms not stated on the page [Fact]. Needs a class name as text; boxes from examples (`det-matching-ntt`) into `ins-derived-boxsam` cover the same path |
| D-FINE-seg | none located | No repository was located in this audit, so there is no licence to cite and nothing to download [Fact]. Overlaps `ins-finetune-rfdetr` and `ins-finetune-maskrcnn` |

## Most useful first

`ml/segmentation/region_order.py` ranks the images nobody labelled by the doubt of a version of regions with scores: the mean
over the cells of the region file of `1 - |2 p - 1|` for the most likely class (the family remaps each class so
its threshold falls at 0.5), most uncertain first (reason `unsure`), one image per group of near-copies first. The
images kept to measure never enter it.

The order is **off**: a version of the segmentation type keeps no order (`WRITES_ORDER` in `ml/segmentation/segment.py`), so
the useful sort shows the default order. The offline replay `tools/eval/segmentation/order.py` (patch grids of the family
from `tools/eval/segmentation/data.py`, with the family's own head) labels rounds of images with four orders (random, the
most uncertain cells, farthest first on the mean patch token, and blocks of farthest first among the most
uncertain) and measures the patch mIoU on images kept apart. The goal was at least 15% fewer labels than random
order to reach the mIoU random reaches at the target, on 2 of 3 public sets (Penn-Fudan pedestrians,
KolektorSDD, Magnetic Tile). No order saved labels steadily: the most uncertain cells lost on pedestrians,
farthest first missed the goal on pedestrians, and the mix passed the target but fell below random order later
in the replay on Magnetic Tile; on KolektorSDD the thin defects cover almost no patch at the default size, so no
order could be measured there. For the same reason a family by example writes no order from its cached regions:
the order detection by example takes from them (farthest first on the mean patch token) is the farthest-first arm of
this replay.

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).

## U-Net or SegFormer

`sem-finetune-segformer` was compared with `sem-finetune-unet` before it was added: the same masks, the same
schedule (15 epochs, at least 60 optimiser steps, batch 4, learning rate 5e-4 for the decoder and 0.2 times that
for the encoder, random mirror), 256 px squashed, the weights of the last epoch, on CPU. The measure is the mIoU
of the classes over the pixels of the held-out images (the background left out). Magnetic tile defects: 5
classes (blowhole, break, crack, fray, uneven), 60 held-out images (12 per class). KolektorSDD: 1 class (a
crack a few pixels wide on a long image), 40 held-out images (20 with a defect).

| Data | Images to learn | U-Net ResNet-18 (14.3 M) | SegFormer-B0 (3.7 M) | SegFormer-B1 (13.7 M) |
|---|---|---|---|---|
| Magnetic tile | 10 | 0.021 | 0.034 | 0.046 |
| Magnetic tile | 25 | 0.016 | 0.049 | 0.049 |
| Magnetic tile | 50 | 0.088 | 0.139 | 0.154 |
| KolektorSDD | 10 | 0.223 | 0.000 | 0.000 |
| KolektorSDD | 25 | 0.379 | 0.000 | 0.319 |
| KolektorSDD | 50 | 0.513 | 0.348 | 0.364 |

The training of B0 took about 0.7 times that of the U-Net, and B1 about the same. On the compact defects of
several classes SegFormer is ahead at every size (B1 0.154 against 0.088 with 50 images); on the thin crack the
U-Net is ahead, and SegFormer finds nothing with 10 images: its decoder answers at a quarter of the input side, so
a region a few pixels wide at 256 px is almost gone. Both are low on magnetic tile with these few images. The
two are kept: SegFormer for regions with some area, the U-Net (or `tile_size`) for thin structures. One run per
cell, with one seed; the differences on magnetic tile at 10 and 25 images are small.

## Measured through the application (#1084)

**Separate objects (`ins-*`).** Penn-Fudan pedestrians, 170 images, 1 class (person): 60 images with 165 object masks labelled to learn, 110 images with 276 object masks kept as reference (the same images as the detection measure, with masks). The measure is the one the version card shows (mask mAP50 with its 95 % bootstrap interval over 110 image groups, 1,000 resamples).

| Family | Variant | Parameters | mask mAP50 (95 % interval) | Recall | Precision |
|---|---|---|---|---|---|
| `ins-finetune-maskrcnn` | R50-FPN | batch 2 | 0.930 (0.902-0.959) | 0.935 | 0.849 |
| `ins-finetune-maskrcnn` | R50-FPN | default (batch 4) | 0.913 (0.883-0.941) | 0.935 | 0.801 |
| `ins-finetune-rfdetr` | seg small | default | 0.928 (0.901-0.960) | 0.931 | 0.915 |
| `ins-derived-boxsam` | small | default, from the RF-DETR detection version | 0.910 (0.868-0.947) | 0.931 | 0.813 |
| `ins-matching-ntt` | small ViT-B/14 | default | 0.702 (0.653-0.762) | 0.783 | 0.493 |

Three runs of Mask R-CNN gave 0.913 to 0.930 with overlapping intervals (the table shows two of them). The RF-DETR segmentation fine-tune reaches the level of Mask R-CNN. `ins-derived-boxsam` turns the boxes of the RF-DETR detection version into masks with no training and is only 0.02 below the fine-tunes, with a lower precision (0.81). `ins-matching-ntt` by example is well below and keeps many false objects (precision 0.49). Results and problems met: https://github.com/karemdm/continuous-learning/issues/1104.

**Class of each pixel (`sem-*`).** Oxford-IIIT Pet with its trimaps as region masks (the pet as one region, class Cat or Dog), 7,349 images: 30 images labelled to learn (22 regions: Dog 12, Cat 10; the rest marked as having no object) and 7,319 kept as reference. The measure is the one the version card shows: mIoU with its 95 % bootstrap interval over the image groups (1,000 resamples), on the application's sample of 300 of the 7,319 reference images.

| Family | Variant | mIoU (95 % interval) | Cat IoU | Dog IoU | Pixel accuracy |
|---|---|---|---|---|---|
| `sem-matching-frost` | DINOv3 ViT-L/16 | 0.733 (0.613-0.842) | 0.628 (0.409-0.835) | 0.838 | 0.887 |
| `sem-matching-insid3` | DINOv3 ViT-S/16 | 0.709 (0.592-0.832) | 0.571 (0.342-0.810) | 0.847 | 0.878 |
| `sem-memory-dense` | DINOv2 ViT-B/14 | 0.534 (0.481-0.587) | 0.504 | 0.565 | 0.803 |
| `sem-matching-patchknn` | DINOv2 ViT-B/14 | 0.528 (0.464-0.582) | 0.471 | 0.584 | 0.808 |
| `sem-finetune-unet` | U-Net ResNet-34 | 0.441 (0.391-0.485) | 0.354 | 0.528 | 0.777 |
| `sem-matching-seggpt` | SegGPT ViT-L (1 example per class) | 0.266 (0.222-0.301) | 0.232 (0.173-0.292) | 0.299 | 0.713 |

Results and problems met: https://github.com/karemdm/continuous-learning/issues/1133. With 30 labelled images the dense head on frozen DINOv2 is ahead of the U-Net fine-tune (0.534 against 0.441), which loses most on Cat. The families by example that match support patches with DINOv3 (FROST, INSID3) are the best on this data, with wide intervals because Cat varies a lot from image to image; part of the gap may come from the backbone, not only from the method. Patch kNN is no better than the dense head on the same backbone. SegGPT with one example image per class finds the pet but does not tell Cat from Dog; runs with more examples per class were not made.
