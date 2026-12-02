# Detection

Boxes around objects of each class. Data: `objects` with `kind: box`; images marked complete give negatives.

## Labels

A project with the `detection` type stores the boxes of each image in its own block of the label file, with its
own `rev`, so boxes and the class of the image never conflict ([ARCHITECTURE 3.2](../ARCHITECTURE.md#32-labels-and-provenance)).
A box is `{id, kind: "box", class, bbox: [x, y, w, h], source, at}`, relative to the image and clamped to it;
degenerate or outside boxes are refused with a code. Next to the boxes the block keeps `complete` (every object
is drawn, the rest is background) and `absent` (classes marked "not here"), the negatives of
[the family contract 2.4](README.md#24-data-each-family-can-use); without them a missing box is unknown.
Boxes are drawn in the Label screen with the box editor ([UX 4.1](../UX.md)): Select and move (V), Box (B), Pan,
the current class from keys 1 to 9, undo and redo, and a keyboard-only flow; "Mark complete" (Ctrl+Enter) and N
("not here" for the current class) give the negatives.

The dataset view a detection family reads (`Labels.box_dataset`, one line per image, the shape of
[2.3.1](README.md#231-what-the-core-hands-to-a-worker)) holds the support boxes (`human`, `corrected`,
`confirmed`; `accepted_batch` only when the project opts in), `absent` and `complete`. An image without a box,
`complete` or `absent` is not listed, so it is never a negative; `complete` is dropped for an image that has a box
left out of the support, because its object would otherwise become background. For a training the core writes
it into the job folder as `dataset.jsonl` (`ml/box_data.py`), each line with the path of the stored original,
its size in pixels and its group (the near-duplicate group, else the image itself); a class with fewer boxes
than the family's `needs.min_per_class` is left out with its boxes, the `complete` mark of their images and
its `absent` marks, and is listed in the model card.
Boxes that come with an imported dataset are either examples (`human`, `via: import`) or kept to measure: a
reference label holds them in the `reference` block of the detection label (`objects` plus `complete`), apart from
the boxes, so Label never shows them and the dataset view never reads them; a person who saves the boxes of the
image takes it out of the evaluation.

**Import** from COCO (`.json`), YOLO (a folder) and CVAT XML for images ([ARCHITECTURE 3.2.1](../ARCHITECTURE.md#boxes-import-from-coco-yolo-and-cvat-xml)):
the names of the classes are mapped to classes of the project (existing, new or ignored), coordinates become relative
and are clamped, and a box with no area or outside the image is refused and reported. The person chooses what the
boxes are for: teach from N images per class and keep the rest as hidden reference, keep all as reference, or teach
from all. The option "These files list every object in each image" (on by default) marks every imported image
Complete, or No object when the file lists no box (an empty YOLO label file, a COCO image with no annotation, a CVAT
image with no shape); an image with a refused shape is not marked. Unchecked, the images with boxes stay In progress.

**Export** to COCO (`annotations.json`), YOLO (`labels/*.txt`, `classes.txt`, `data.yaml`) or CVAT XML for images
([ARCHITECTURE 3.2.1](../ARCHITECTURE.md#321-labelled-datasets-import-with-classes-and-export)): the images are flat in
`images/`, the coordinates are written in each format's own units and read back by the import to the same boxes. Only the
boxes of the label are exported, never the reference boxes. No format says that an image is complete: on import, the
option "These files list every object in each image" marks the images again (Complete, or No object with no box).

**Suggestions.** The boxes a version predicts for an image nobody labelled become suggestions of kind `box`
in the detection block of its label, with the model, the run, the score and a level, *Likely* or *Uncertain*,
never a percentage ([ARCHITECTURE 3.2](../ARCHITECTURE.md#32-labels-and-provenance)). A person answers one box at
a time with the review routes of every type: accept (`confirmed`), correct its class (`corrected`) or reject it
(kept in `rejected_suggestions`, never a negative), and undo the last answer. An image kept to measure stays
blind: its suggestions are held back by the reference rule of the review.

Primary metric: mAP50 (mAP50-95 informative). Few-shot detection outside common-object domains is weak (CD-FSOD
22.4 on average with large models; NEU-DET at most 23.7 [Fact, RESEARCH.md]), so detection is presented as a
labelling accelerator: its boxes are suggestions to review.

## Training, versions and suggestions

`POST .../types/detection/train` with a detection family (`produces: boxes`, `needs.data: boxes`, `fit` and
`predict` in a worker) queues an `ml_train` job on the lane of the device (`ml/detect.py`):

1. The examples are the dataset view above, every box of the support (full replay); a class with fewer boxes than
   `needs.min_per_class` is left out and listed in the card. Without any class the request is refused
   (`not_enough_examples`).
2. Training and validation are split by the main class of each image and by near-duplicate group, with the seed
   of the parameters. The worker gets the training images as `dataset.jsonl` and the validation images without
   their boxes.
3. The worker writes its artefact, the boxes of the validation images and the boxes of every image nobody
   labelled in the type (the reference images among them), all as `boxes.jsonl`; the core checks them and applies
   NMS per class and the score threshold (`score_threshold`, `nms_iou`).
4. **Levels**: a box is *Likely* from a score calibrated on the validation boxes (`ml/box_levels.py`): going down
   from the best score, the lowest score where the boxes kept are at least 10 and the Wilson lower bound of their
   share of right boxes is at least 0.9; otherwise it is *Uncertain*. A validation box is right when it matches a
   box of the person (same class, IoU 0.5); a box that matches nothing is wrong only on an image marked complete
   or for a class marked absent there, otherwise it does not count (open world). The reference images are never
   used for this.
5. **Measure**: mAP50 and mAP50-95 on the reference boxes of the images still in the evaluation (section
   Evaluation), from the boxes after NMS and before the score threshold; recall and precision at the threshold.
   A reference image the worker could not read is counted in `without_answer`.
6. **Version** `models/m<N>/`: the artefact (`weights/`), `answers.json` (the boxes of every image it answered,
   each with its level) and the immutable card: family, variant, parameters, classes, `counts` (`classes`,
   `support_images`, `instances`), the support per class and the classes left out, the split, `levels` (the
   calibrated score and how it was found), `suggested` (images and boxes per level), `measure`, `artefact`,
   `timing` (`fit_s`, `predict_ms_per_image`, `device`), the number of `warnings` (unreadable images),
   `licences` and `research_only`.

Nothing is promoted automatically: a person makes a version current (`POST .../models/{n}/current`, one current
version per functionality), which writes its answers as suggestions of kind `box` on the images nobody labelled.
`POST .../predict` runs the current version again on the images nobody labelled (new images included). Versions
keep their `answers.json`, so two versions can be compared on the same reference images.

## Approaches

| Approach | When | Cost |
|---|---|---|
| `derived` | a region (semantic) or anomaly model already exists; the object is a blob | no new network; connected components of the map |
| `matching` | from 1 to about 10 boxes per class | heavy per image (automatic masks + embedding), background job, GPU recommended |
| `finetune` | from about 30 to 50 instances per class | GPU: minutes to an hour; CPU: hours, warned |

## Families

| Family id | Network | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `det-derived-regions` | Connected components of a region or anomaly map | inherits the source family | none | good / good | source map | via source | practical | planned |
| `det-matching-ntt` | SAM 2.1 automatic masks + DINOv2 prototypes of the exemplars (No-Time-to-Train style; own implementation) | Apache-2.0 (code of the method and both components) [Fact] | SAM 2.1 tiny to large + DINOv2 S to L; 36.8 nAP COCO 30-shot and 22.4 CD-FSOD with the large ones [Fact] | batch / good | SAM 1024 px; DINOv2 crops 224 | partial (components) | practical | planned |
| `det-matching-owlv2` | OWLv2 image-conditioned queries (no text) | Apache-2.0 [Fact] | base patch16 [Fact]; about 600 MB [Estimate] | batch / good | 960 px [Verify] | [Verify] | experimental for abstract classes | planned |
| `det-finetune-rfdetr` | RF-DETR | Apache-2.0 for Nano to Large; XL/2XL under PML 1.0 not offered [Fact] | Nano, Small, Medium, Base, Large; sizes [Verify] | Nano slow / good | multiples of the patch size per variant [Verify] | yes [Verify] | proven on RF100-VL style data | planned |
| `det-finetune-dfine` | D-FINE or RT-DETR (second DETR family, no YOLO code) | Apache-2.0 [Verify] | S, M, L, X [Verify] | slow / good | 640 px | yes [Verify] | practical | planned |
| `det-matching-sam3` | SAM 3 with exemplars | SAM License, gated [Fact] | 0.9 B | no / good | 1008 px | [Verify] | proven (paper) | planned |

`fake-detect` is a test family (hidden in the interface): it keeps the mean box of each class and predicts, for
every class, boxes around it moved and scored by a generator seeded with the SHA-256 of the image bytes, each with
a near copy that the core's NMS removes. It needs only NumPy, so the whole detection path (dataset view,
`boxes.jsonl`, suggestions, card and measure) runs without PyTorch.

Ultralytics and YOLOE (AGPL-3.0) are not integrated. GroundingDINO fine-tuning (used by the CD-FSOD challenge
winners) needs its licence read first [Verify].

## Parameters

| Parameter | Families | Default |
|---|---|---|
| `score_threshold`, `nms_iou` | all | 0.3, 0.5; tuned on the support by cross-validation when `auto` |
| `min_area` | derived | 0.1% of the image |
| `sam_variant`, `dino_variant`, `points_per_side`, `top_k_exemplars` | ntt | small + ViT-B on GPU, tiny + ViT-S on CPU; 32; 5 |
| `variant`, `resolution`, `epochs`, `lr`, `batch`, `freeze_backbone` | finetune | Base on GPU, Nano on CPU; family default; 50 GPU, 20 CPU |

## Recommended family

| Device | Rule |
|---|---|
| GPU | under 30 instances per class: `det-matching-ntt` (SAM 2.1 small + DINOv2 ViT-B); from 30: `det-finetune-rfdetr` Base. If a region or anomaly model is current and the objects are blobs, `det-derived-regions` is offered first because it is free |
| CPU | `det-derived-regions` when possible; otherwise `det-finetune-rfdetr` Nano from 30 instances per class (time estimate shown); `det-matching-ntt` with tiny + ViT-S only as a background job |

## Continual learning

Matching: the exemplar set grows with every box; no training. Fine-tune: periodic with full replay; new classes
extend the head and need a new fine-tune.

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. mAP is computed with the COCO rules (101-point AP, IoU 0.5 and 0.5 to 0.95) and comes with a 95% group-bootstrap interval, recall and precision at the chosen score threshold, AP per class with its number of images and boxes, and "Not enough data" for a class with fewer than 10 reference boxes; a large reference is measured on a frozen subset of at most 300 images (details in [evaluation.md](evaluation.md#23-what-is-measured-now)). See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).
