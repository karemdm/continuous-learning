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
`confirmed`; `accepted_batch` only when the project opts in), `absent` and `complete`. Only Complete and No object
images are listed (the ones marked complete): an In progress image (boxes or an absent mark, not complete) may miss
objects, which would be taught as background, so it never trains detection, and an image with no label is unknown;
`complete` is dropped for an image that has a box
left out of the support, because its object would otherwise become background. For a training the core writes
it into the job folder as `dataset.jsonl` (`ml/detection/box_data.py`), each line with the path of the stored original,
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
boxes of the label are exported; the boxes an import kept to measure leave too when the export option asks for them. No format says that an image is complete: on import, the
option "These files list every object in each image" marks the images again (Complete, or No object with no box).

**Suggestions.** The boxes a version predicts for an image nobody labelled become suggestions of kind `box`
in the detection block of its label, with the model, the run, the score and a level, *Likely* or *Uncertain*,
never a percentage ([ARCHITECTURE 3.2](../ARCHITECTURE.md#32-labels-and-provenance)). A person answers one box at
a time with the review routes of every type: accept (`confirmed`), correct its class (`corrected`) or reject it
(kept in `rejected_suggestions`, never a label), and undo the last answer. A rejected box is not suggested again
on its image: the next version leaves out a box of the same class that overlaps it at IoU 0.5. Info lists the
rejected boxes of the image by class with Forget (and Undo), after which the next version may suggest them again;
rejections never enter the support or the measure. An image kept to measure stays
blind: its suggestions are held back by the reference rule of the review.

Primary metric: mAP50 (mAP50-95 informative). Few-shot detection outside common-object domains is weak (CD-FSOD
22.4 on average with large models; NEU-DET at most 23.7 [Fact, RESEARCH.md]), so detection is presented as a
labelling accelerator: its boxes are suggestions to review.

## Learning again on its own

The setting of classification (Models > Train, "Learn again on its own", off by default, `models/auto_learn.json`)
also serves a type of boxes, with the same rule and its own unit: an example is an image of the support, **Complete
or No object** (the images a detection family learns from; an In progress image may miss objects and does not
count). After `every` new such images since the newest version (5 to 1000, 20 by default) the server queues the
`ml_train` of the family, variant and parameters of that version on the best device, with `origin` `auto` (Runs
marks it Auto). It needs at least 10 complete images and a first version made by a person, and it pauses while a
version is pinned as current, while the weights of any component of the variant are missing (it never downloads:
the consent is a person's) and for a minute after a training on its own ended; a failure is tried again after
`every` more images. It is checked after each write of boxes and each answer to a suggested box.

## Training, versions and suggestions

`POST .../types/detection/train` with a detection family (`produces: boxes`, `needs.data: boxes`, `fit` and
`predict` in a worker) queues an `ml_train` job on the lane of the device (`ml/detection/detect.py`):

1. The examples are the dataset view above, every box of the support (full replay); a class with fewer boxes than
   `needs.min_per_class` is left out and listed in the card. Without any class the request is refused
   (`not_enough_examples`).
2. Training and validation are split by the main class of each image and by near-duplicate group, with the seed
   of the parameters. The worker gets the training images as `dataset.jsonl` and the validation images without
   their boxes; a family that trains (`approach: finetune`) also gets their boxes as `validation.jsonl`, to pick
   its best epoch (the levels are calibrated on the same images, as in classification; the measure never is).
   Fine-tuning steps the optimiser a few times an epoch on a small set (batches accumulated to about 16
   images on a large one) and makes at least 300 steps, so a small project runs more epochs than asked; early
   stopping waits for that minimum.
3. The worker writes its artefact, the boxes of the validation images and the boxes of every image nobody
   labelled in the type (the reference images among them), all as `boxes.jsonl`; the core checks them and applies
   NMS per class and the score threshold (`score_threshold`, `nms_iou`).
4. **Levels**: a box is *Likely* from a score calibrated on the validation boxes and, for a family by example,
   on the support boxes it scored leaving each image out (`support.boxes.jsonl`; out of sample, as the
   leave-one-out answers of classification) (`ml/detection/box_levels.py`): going down
   from the best score, the lowest score where the boxes kept are at least 10 and the Wilson lower bound of
   their share of right boxes is at least 0.9, walked as the two fixed sequences of classification (at least 30
   boxes when all are right; the second from 61, so one wrong box near the top does not remove the level);
   otherwise it is *Uncertain*. An *Uncertain* box with at least 80 % of its area
   inside a better box of its class (a part of the same object, such as the legs of a person boxed twice) is not
   suggested; NMS keeps such a box because its IoU with the larger one is low. A *Likely* box and a box that scores
   higher than the one around it always stay. This step is for the suggestions only, never for the measure. A validation box is right when it matches a
   box of the person (same class, IoU 0.5) and wrong when it matches nothing; it counts only on an image marked
   complete or for a class marked absent there, where a wrong box would be seen too. On any other image only the
   right boxes could be seen, and counting them alone would make the boxes look right more often than they are
   (open world: the promised share of right Likely boxes would not hold). The reference images are never used for
   this. On a small project the rule often finds no such score: few images are marked complete, and one wrong box
   among the best ten already keeps the bound below 0.9. The rule is not loosened for it; the card keeps
   `levels.likely.more_images`, at least about how many more images marked complete are needed: the boxes from
   each score up keep their share of right boxes and grow at the rate of counted boxes per complete image so far,
   and the most favourable score wins (none when no score has a share above 0.9 or the number passes 1000). The
   Label screen says it where it would say "No Likely boxes to accept". The number is an estimate over the ranking of the version that
   suggests, not a floor that only goes down: a new version ranks its boxes differently, so it can grow after
   more labels. When the scores do not separate right boxes from wrong ones (scores close to 1 for both, as
   matching often gives), more images alone may not make Likely reachable and every box stays *Uncertain*.
5. **Measure**: mAP50 and mAP50-95 on the reference boxes of the images still in the evaluation (section
   Evaluation), from the boxes after NMS and before the score threshold; recall and precision at the threshold.
   A reference image the worker could not read is counted in `without_answer`.
6. **Version** `models/m<N>/`: the artefact (`weights/`), `answers.json` (the boxes of every image it answered,
   each with its level), `measure_boxes.json` (the boxes its measure scored, before the score threshold, which By
   group and Compare read so they give the numbers of Measure; Measure again writes it anew) and the immutable card: family, variant, parameters, classes, `counts` (`classes`,
   `support_images`, `instances`), the support per class and the classes left out, the split, `levels` (the
   calibrated score and how it was found), `suggested` (images and boxes per level), `measure`, `artefact`,
   `timing` (`fit_s`, `predict_ms_per_image`, `device`), the number of `warnings` (unreadable images),
   `licences` and `research_only`.
7. **Order** (a family by example): the images nobody labelled, but the ones kept to measure, are put in the most
   useful order and kept as `models/m<N>/order.json` for "Most useful first" in Label (`ml/detection/box_order.py`). The
   vector of an image is the mean of its cached region vectors; the order goes farthest first from the vectors of
   the support (k-center), the first image of each near-duplicate group in place and the others after every group
   had one; the images kept to measure come last in Label. Every image carries the reason Adds variety.

While no version was made current, each new version writes its answers as suggestions of kind `box` on the images
nobody labelled (the live loop, as in classification). A person may make a version current (`POST
.../models/{n}/current`, one current version per functionality), which writes its answers; from then on a newer
version writes nothing until it is made current.
`POST .../predict` runs the current version again on the images nobody labelled (new images included). Versions
keep their `measure_boxes.json`, so two versions can be compared on the same reference images.

**Check.** A Learn also predicts on the images marked as having no object: complete with no box, or with a class
marked absent and no box (never on a complete image with boxes). When a box kept after the score threshold of the
version contradicts the mark (any box on a complete image, a box of the absent class otherwise), the image is
flagged: those boxes become suggestions with `check: true` (`Labels.suggest_checks_many`), under the same rule as
the other suggestions (only while no version was made current, or by the current one). The label does not change:
accepting a check takes the mark off (the complete mark, or the absent mark of its class) and its undo puts it
back; rejecting it keeps the label, and the same version never flags that image again. The checks are not in
`answers.json`; the card and the job result count them in `checked` (`{images, found}`).

## Approaches

| Approach | When | Cost |
|---|---|---|
| `derived` | a region (semantic) or anomaly model already exists; the object is a blob | no new network; connected components of the map |
| `matching` | from 1 to about 10 boxes per class | heavy per image (automatic masks + embedding), background job, GPU recommended |
| `finetune` | from about 30 to 50 instances per class | heavy; GPU recommended, and on a CPU the app offers it with a warning (`slow`) |

## Families

| Family id | Network | Licence | Variants and weights | CPU / GPU | Input | ONNX | Maturity | Status |
|---|---|---|---|---|---|---|---|---|
| `det-derived-regions` | none: the region maps of a version of a region family (`sem-*`) or the anomaly maps of a version of an anomaly family (`ano-*`) of the same project, cut at `region_threshold`, cleaned (`morphology`) and labelled in 4-connected components; a blob under `min_area` is left out; the score of a box is the mean probability of its cells ([card](../../src/continuous_learning/ml/families/det-derived-regions/README.md)) | inherits the licences of its source version | no weights | good / good | the grid of the source | no: a version is its source and parameters | experimental | available |
| `det-matching-ntt` | SAM 2.1 automatic masks + DINOv2 patch tokens pooled under each mask, scored against the exemplars of each class and a negative bank (No-Time-to-Train style; own implementation, [card](../../src/continuous_learning/ml/families/det-matching-ntt/README.md)) | Apache-2.0 (code of the method and both components) [Fact] | four pairs: SAM 2.1 Hiera-T + DINOv2 ViT-S/14 (CPU default, 244 MB), Hiera-S + ViT-B/14 (GPU default), Hiera-B+ + ViT-B/14, Hiera-L + ViT-B/14; 36.8 nAP COCO 30-shot and 22.4 CD-FSOD with the large ones in the paper [Fact] | batch / good | SAM 1024 px; DINOv2 448 px (32 x 32 tokens) | no: a version is its references | practical | available |
| `det-matching-owlv2` | OWLv2 image-conditioned queries (no text): one box and class embedding per patch, the 300 of highest objectness scored against the exemplars with the matching of `det-matching-ntt` ([card](../../src/continuous_learning/ml/families/det-matching-owlv2/README.md)) | Apache-2.0 code and weights, not gated [Fact] | B/16 and L/14: the ensemble weights of `google/owlv2-*-ensemble`, pinned [Fact] | batch / good | 960 px (B/16), 1008 px (L/14), padded to a square | no: a version is its references | experimental (for abstract classes) until compared with `det-matching-ntt` on the same reference images | available (experimental) |
| `det-finetune-rfdetr` | RF-DETR (`RfDetrForObjectDetection` of `transformers`), new class heads, the whole network fine-tuned on every box ([card](../../src/continuous_learning/ml/families/det-finetune-rfdetr/README.md)) | Apache-2.0 for Nano to Large; XL/2XL under PML 1.0 not offered [Fact] | Nano, Small, Medium, Base, Large: the COCO weights of `Roboflow/rf-detr-*`, pinned [Fact] | slow / good | 384 (Nano), 512, 576, 560 (Base), 704 px (Large); `resolution` rounds to the patch size times the windows | yes: scores and boxes of every query | experimental until compared with `det-matching-ntt` on the same reference boxes | available (experimental) |
| `det-finetune-dfine` | D-FINE (`DFineForObjectDetection` of `transformers`), the second DETR family (HGNetV2 backbone, no YOLO code), new class heads, the whole network fine-tuned on every box ([card](../../src/continuous_learning/ml/families/det-finetune-dfine/README.md)) | Apache-2.0 code and weights [Fact]; chosen over RT-DETR for the finer boxes at the same sizes | Nano, Small, Medium, Large, X-Large: the COCO weights of `ustc-community/dfine-*-coco`, pinned (the Objects365 ones are not offered) [Fact] | slow / good | 640 px; `resolution` rounds to 32 | yes: scores and boxes of every query | experimental until compared with `det-finetune-rfdetr` on the same reference images | available (experimental) |
| `det-finetune-deimv2` | DEIMv2 (the model code of the authors, not shipped: downloaded unchanged at a pinned commit after the licence is accepted; HGNetv2 backbone, light encoder, D-FINE-style decoder), the third DETR family and the one with sizes a CPU can fine-tune, new class heads, the whole network fine-tuned on every box ([card](../../src/continuous_learning/ml/families/det-finetune-deimv2/README.md)) | DEIMv2 License: research and other non-commercial use, code and weights; recorded as `research_only` [Fact] | Atto (0.5 M parameters, 23.8 COCO AP, 320 px), Femto (1.0 M, 31.0, 416 px), Pico (1.5 M, 38.5), N (3.6 M, 43.0): the COCO weights of `Intellindust/DEIMv2_HGNetv2_*_COCO`, pinned, not gated [Fact, README] | slow / good | 320, 416 or 640 px by variant; `resolution` rounds to 32 | yes: scores and boxes of every query | experimental until compared with `det-finetune-dfine` on the same reference images | available (experimental) |

`det-matching-ntt` learns without training. SAM 2.1 cuts every image into regions (automatic masks from a grid
of `points_per_side` points) and DINOv2 describes each region by the mean of its patch tokens under the mask. Each
box a person drew becomes an exemplar of its class (SAM decodes the box into a mask first); the regions of the
images marked complete that touch no box are negatives, except those as close to the exemplars as the exemplars
are to each other (an object left unboxed, which would otherwise push every score down). Each predicted image also
gets guided regions: SAM prompted at the patches that look most like the exemplars, so a new example can find
objects the automatic masks never cut (they depend on the exemplars and are not cached). A region's score is the softmax between the mean of its
`top_k_exemplars` best cosine similarities to the exemplars of its best class and the same against the negatives,
so it is 0 to 1. `score_threshold` (0.10 to 0.90) and `nms_iou` (0.30 to 0.90) take any number in steps of 0.05; left empty they are tuned on the support, one image left out at a
time (best F1 at IoU 0.5; false positives only count on complete images); the card keeps the tuned values
(`tuned`) and the next predictions use them. On a support of a few images the F1 curve is often flat, so the tuned threshold can move a
lot between versions (0.5 one time, 0.9 the next) while the suggestions change little. The regions of an image are kept in `cache/matching/<SAM variant>_p
<points>_<DINOv2 variant>-448/`, so a new box only scores again; the SAM embeddings of the support images stay in
the SAM cache (`cache/sam/`, under its disk ceiling) for the next boxes on them. The training asks once for the
consent to download both weights files (`weights_consent_required` names both components and gives the summed
size). On a CPU it is a background job (masks, embeddings, matching phases, with the time left).

`det-derived-regions` follows the current version of the segmentation type (else its newest version of a region family) or, when the project has none or the parameter `source` says `anomaly`, the current version of the anomaly type (else its newest one with a threshold); a class of the boxes is derived from the region class of the same name (for an anomaly version, from the defect class of the same name: the reserved class Normal is never a source), and without a version or a namesake the family is refused with `derived_source_missing` and the reason. An anomaly version is run through the `predict` of its family with its bank and backbone files, and its patch map is put on the scale of its score map (0 at the median Normal score, 0.5 at its threshold, 1 at `t + (t - m)`), so `region_threshold` 0.5 cuts at the anomaly threshold and the score of a box is the mean of that scale over its piece. Every image the type has not answered is run (the labels of the anomaly type and of the boxes are separate: an image labelled Normal or Defect there is still predicted here); an image whose map never reaches the threshold of the anomaly version gets no box, so a defect the anomaly model cannot see (subtle ones, few Normal images) gets none either, and a lower `region_threshold` follows a lower cut. `min_relative_area` (0.15 by default, anomaly maps only) leaves out a piece smaller than that share of the largest piece of the image: the small fragments a defect leaves are not boxes of their own. The card records the `source` (version, family, variant, class map); predict and Measure again follow that same version, and the version is *stale* when the segmentation type has a different source version since. Nothing is promoted by it.

`GET .../models` answers, for a type of boxes, `state.derived` (`{available, reason, model}`: `reason` is `no_version` or `no_common_class` when the family cannot be used) and, on each card, `source` and `stale`. In the Learn picker `det-derived-regions` comes first and is marked Recommended when `available`, and is disabled with the reason otherwise. A stale version shows a "Source changed" mark on its card and in the list of versions; a version that follows an anomaly version is stale when the anomaly type has a different source version since.

`det-matching-owlv2` keeps everything after the regions from `det-matching-ntt` (exemplars and negatives, the
doubtful negatives, the score, the tuning, the support boxes) and changes the regions: OWLv2 runs once per image
(padded to a square, 960 or 1008 px) and its 300 patches of highest objectness, each with its box and class
embedding, are the regions, cached in `cache/matching/owlv2-<variant>-<input size>/`. A box a person drew becomes
the class embedding of the patch whose box overlaps it best. No text query is used, and no guided regions are
needed, since every patch already predicts a box. The weights are downloaded once with consent (extra `owl`).

`fake-detect` is a test family (hidden in the interface): it keeps the mean box of each class and predicts, for
every class, boxes around it moved and scored by a generator seeded with the SHA-256 of the image bytes, each with
a near copy that the core's NMS removes. With the parameter `score_by_fit` the score is the overlap with the mean
box instead of a random number, so the best boxes are also the right ones and Likely boxes appear. It needs only NumPy, so the whole detection path (dataset view,
`boxes.jsonl`, suggestions, card and measure) runs without PyTorch.

Ultralytics and YOLOE (AGPL-3.0) are not integrated. GroundingDINO fine-tuning (used by the CD-FSOD challenge
winners) needs its licence read first [Verify].

## Networks not included

**Coverage.** The app uses five detection networks: RF-DETR, D-FINE and DEIMv2 (fine-tuned), OWLv2 (image-conditioned) and SAM 2.1 with DINOv2 (matching by example), plus regions derived from segmentation or anomaly maps with no new network. Left out: YOLO families (AGPL or GPL), cloud-only detectors, text-prompt detectors, real-time DETR variants that duplicate the three kept, and few-shot detectors with no maintained code or clear weight licence.

Networks checked in the detection search and left out. `[Fact]` was read at the source or in the Hugging Face API
(`gated`, licence tag); `[Verify]` needs a check before anything is built; `[Estimate]` is a judgement.

| Network | Source | Reason |
|---|---|---|
| Ultralytics YOLO (v8 to 11), YOLOE | [GitHub](https://github.com/ultralytics/ultralytics) | AGPL-3.0 [Fact]; not integrated |
| YOLOv10 | [GitHub](https://github.com/THU-MIG/yolov10), [HF](https://huggingface.co/jameslahm/yolov10n) | AGPL-3.0 code and weights [Fact] |
| YOLOv9 (official) | [GitHub](https://github.com/WongKinYiu/yolov9) | GPL-3.0 [Fact]; little gain over `det-finetune-rfdetr` and `det-finetune-dfine`, which are Apache-2.0 [Estimate] |
| YOLO-World | [GitHub](https://github.com/AILab-CVC/YOLO-World), [HF](https://huggingface.co/wondervictor/YOLO-World) | GPL-3.0 code and weights, not gated [Fact]; builds on MMYOLO (GPL-3.0, last push 2024-07) [Fact]; Grounding DINO (own row below) covers open vocabulary |
| RTMDet and MMDetection | [GitHub](https://github.com/open-mmlab/mmdetection) | Apache-2.0 [Fact], last push 2024-08 [Fact]; heavy mmcv stack and little gain over `det-finetune-rfdetr` and `det-finetune-dfine` [Estimate]; weights not checked [Verify] |
| Detection from MultimediaTechLab/YOLO (YOLOv9 re-implementation) | [GitHub](https://github.com/MultimediaTechLab/YOLO) | MIT code [Fact]; weights not checked [Verify]; little gain over `det-finetune-rfdetr` and `det-finetune-dfine` [Estimate] |
| LW-DETR | [GitHub](https://github.com/Atten4Vis/LW-DETR), [HF](https://huggingface.co/xbsu/LW-DETR) | Apache-2.0, weights not gated [Fact]; RF-DETR is built on it [Verify], so duplicate of `det-finetune-rfdetr` |
| D-FINE, RT-DETR, RT-DETRv2 | [GitHub](https://github.com/Peterande/D-FINE), [GitHub](https://github.com/lyuwenyu/RT-DETR) | Apache-2.0 [Fact]; duplicate of `det-finetune-dfine` |
| DEIM (v1) | [GitHub](https://github.com/Intellindust-AI-Lab/DEIM) | Apache-2.0 [Fact]; same decoder lineage as D-FINE, so duplicate of `det-finetune-dfine`; DEIMv2 has its own row |
| SAM 3 | [docs/models/README.md](README.md) | Gated [Fact]; see the SAM 3 row of [interactive.md](interactive.md#networks-not-included) |
| T-Rex2, DINO-X, Grounding DINO 1.5 / 1.6 | [GitHub](https://github.com/IDEA-Research/T-Rex) | Cloud API with a key [Fact, README]; data would leave the machine |
| Co-DETR | [GitHub](https://github.com/Sense-X/Co-DETR) | MIT [Fact]; Swin-L / ViT-L only, very heavy GPU and no gain over RF-DETR Large for box suggestions [Estimate]; HF gating not checked [Verify] |
| CountGD | [GitHub](https://github.com/niki-amini-naieni/CountGD), [HF](https://huggingface.co/nikigoli/CountGD) | MIT code and weights, not gated [Fact]; a 1.2 GB checkpoint plus Swin-B Grounding DINO and BERT, custom CUDA ops, GPU only,; trained on FSC-147 for counting dense identical objects, so its boxes are tight on small items and weaker on a single large object [Estimate]; too slow to build and run for the gain over `det-matching-owlv2` and the SAM + DINOv2 matching of `det-matching-ntt` [Estimate] |
| DE-ViT | [GitHub](https://github.com/mlzxy/devit) | MIT code [Fact]; checkpoints only on a Rutgers Box link, no Hugging Face mirror, weights licence not stated [Fact]; detectron2 is hard to install on Windows, the author no longer maintains the repository and reports a loss bug fixed after the released checkpoint [Fact, README]; too large and slow to build and run for the gain over `det-matching-owlv2` and the SAM + DINOv2 matching of `det-matching-ntt` [Estimate]; on its own benchmark it falls from 34.0 nAP on COCO to 5.9 mAP on CD-FSOD without fine-tuning (docs/RESEARCH.md). |
| FM-FSOD (few-shot detection with foundation models) | [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Han_Few-Shot_Object_Detection_with_Foundation_Models_CVPR_2024_paper.pdf) | No public code repository found [Verify] |
| Detic | [GitHub](https://github.com/facebookresearch/Detic) | Apache-2.0 [Fact], last push 2024-03; weights terms unread [Verify]; Grounding DINO and `det-matching-owlv2` cover open vocabulary [Estimate] |
| GLIP | [GitHub](https://github.com/microsoft/GLIP) | MIT [Fact]; older than Grounding DINO, little gain over Grounding DINO [Estimate] |
| GLEE | [GitHub](https://github.com/FoundationVision/GLEE) | MIT [Fact]; heavy universal model, little gain over Grounding DINO [Estimate]; weights not checked [Verify] |
| Florence-2 | [HF](https://huggingface.co/microsoft/Florence-2-base) | MIT, not gated [Fact]; a vision-language text decoder: little gain over Grounding DINO for boxes [Estimate] |
| DETR, Deformable DETR, YOLOS, DETA | [HF](https://huggingface.co/facebook/detr-resnet-50), [GitHub](https://github.com/hustvl/YOLOS) | Apache-2.0 or MIT [Fact]; 2020 to 2023 generation, little gain over `det-finetune-rfdetr` and `det-finetune-dfine` [Estimate] |
| DiffusionDet | [GitHub](https://github.com/ShoufaChen/DiffusionDet) | Licence not recognised by GitHub, last push 2022 [Fact] |
| Rotated boxes: MMRotate, ReDet, OBBDetection, LSKNet, yolov5_obb, DEIMv2_OBB | [MMRotate](https://github.com/open-mmlab/mmrotate), [DEIMv2_OBB](https://github.com/brook-cheng/DEIMv2_OBB) | A box here is axis-aligned (`bbox: [x, y, w, h]`) [Fact]; rotated boxes need a new annotation kind first. Code: Apache-2.0 (MMRotate, last push 2024-09), GPL-3.0 (yolov5_obb), unrecognised (LSKNet, DEIMv2_OBB, a third-party fork) [Fact] |
| Small-object papers: EFSI-DETR, SSC-DETR, MSFR-DETR, DOL-DETR, LiG-DETR | [EFSI-DETR](https://arxiv.org/abs/2601.18597) | No public code or weights found [Verify] |
| SAHI (sliced inference) | [GitHub](https://github.com/obss/sahi) | MIT [Fact]; a wrapper around any detector, not a network: a possible component for small objects, not a family |
| DEIMv2 S, M, L, X | [Intellindust-AI-Lab/DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) | Atto to N are in the families above. The larger sizes (S 50.9 COCO AP at 9.7 M parameters and 49.5 GFLOPs, M 53.0, L 56.0, X 57.8) use a vision-transformer backbone distilled from or taken from DINOv3 [Fact, README]; their weights are ungated like the others [Fact]. Left out for cost: they need the vision-transformer backbone and its adapter downloaded and loaded as well, run at 5 to 30 times the GFLOPs of N, and fall in the range of D-FINE Small to X-Large and RF-DETR, which the app already offers [Estimate] |
| RT-DETRv4 | [RT-DETRs/RT-DETRv4](https://github.com/RT-DETRs/RT-DETRv4) | Apache-2.0 code [Fact]; 49.8 to 57.0 COCO AP from S to X [Fact, README]; checkpoints are Google Drive files and the training distils from a DINOv3 teacher [Fact]. Same real-time DETR class as `det-finetune-rfdetr` and `det-finetune-dfine`; no gain shown for few-shot fine-tuning [Estimate] |
| Grounding DINO | [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) | Apache-2.0 code [Fact]; the README states no weights licence [Fact]; compiles in CPU-only mode without CUDA [Fact, README]. It needs a name for the concept, and the concepts this app learns have no common name, so `det-matching-ntt` and `det-matching-owlv2` (examples, not text) fit better |
| YOLOX | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache-2.0 code; weights on GitHub releases with no separate licence stated [Fact]; Nano 0.91 M and Tiny 5.06 M parameters, 25.8 and 32.8 COCO AP [Fact, README]. Duplicates `det-finetune-rfdetr` and `det-finetune-dfine` |
| Slim-DETR | none located | No repository was found at the paths tried (404), so there is no licence to cite and nothing to download [Fact]. Duplicates `det-finetune-rfdetr` and `det-finetune-dfine` for the small-object role [Estimate] |

## Rejections and order, measured

Offline on the cached regions of three public datasets (Penn-Fudan pedestrians 90 images, RF100 aquarium 60 and
apples 60), with `tools/eval/detection/data.py` (regions and exemplars from the worker itself, SAM 2.1 Hiera-T +
DINOv2 ViT-S/14), 5 seeds and paired bootstrap on images. These are the numbers the choices follow.

**A rejected box** (`tools/eval/detection/rejections.py`, 5 or 10 support images, 10 or 30 reviewed images, 0 or 20%
of wrong rejections). M1 hides it on its image (shipped: a box of the class at IoU 0.5 with a standing rejection
is not suggested again); M2 also turns the rejected region into a negative of its class. The rule of
classification applies: M2 ships only if the lowest bound of the mAP50 difference is at least -0.005 and some
setting gains.

| Data | Method | Repeat rate | Wrong boxes left elsewhere (vs M0) | mAP50 difference (worst; lowest bound) | Settings with a gain |
|---|---|---|---|---|---|
| Penn-Fudan | M1 | 0.000 | 1.000 | 0.0000; 0.0000 | 0 of 40 |
| Penn-Fudan | M2 | 0.000 | 0.417 | -0.0503; -0.0884 | 0 of 40 |
| aquarium | M1 | 0.000 | 1.000 | 0.0000; 0.0000 | 0 of 40 |
| aquarium | M2 | 0.000 | 3.810 | -0.0305; -0.1405 | 0 of 40 |
| apples | M1 | 0.000 | 1.000 | 0.0000; 0.0000 | 0 of 40 |
| apples | M2 | 0.000 | 1.350 | -0.3399; -0.5266 | 1 of 40 |

M2 costs mAP50 on every dataset (a rejected region often holds part of a right object), so a rejection never
becomes a negative; it only hides its box.

**The order** (`tools/eval/detection/order.py`, rounds of 5 images up to 40, from 20 random images as the target): the
images needed to reach the mAP50 of 20 random images, and the saving against random. An order ships when it
saves at least 15% on two datasets of three.

| Data | Random | Uncertain boxes | k-center (shipped) | Mix |
|---|---|---|---|---|
| Penn-Fudan | 15 | 6 (+56%) | 5 (+66%) | 5 (+66%) |
| aquarium | 14 | 13 (+4%) | 9 (+33%) | 9 (+34%) |
| apples | 14 | 18 (-30%) | 5 (+63%) | 5 (+63%) |

## Speed

`continuous-learning bench --family det-matching-ntt [--device auto|cpu|cuda:0] [--n 20] [--images FOLDER]
[--download]` measures the family: its worker predicts `n` images (the first images of a
folder, or generated ones) with the networks of the default variant for the device, without the region cache, and
prints images per second of the predict loop and the peak resident memory of the worker. Matching against the
examples costs little next to the regions, so the figure is what a new image costs the first time; an image whose
regions are in the cache only scores again. The result is kept in `<workspace>/bench.json` under
`det-matching-ntt:<variant>:<device>`.

## Parameters

| Parameter | Families | Default |
|---|---|---|
| `score_threshold`, `nms_iou` | all | 0.3, 0.5; tuned on the support by cross-validation when empty |
| `min_area` | derived | 0.1% of the image |
| variant (the SAM 2.1 + DINOv2 pair), `points_per_side`, `top_k_exemplars` | ntt | Hiera-S + ViT-B on GPU, Hiera-T + ViT-S on CPU; 32 (16 on CPU); 5 |
| `variant`, `resolution`, `epochs`, `learning_rate`, `batch_size`, `freeze_backbone`, `patience` | rfdetr | Base on GPU, Nano on CPU; the input of the variant; 50 (20 on CPU); 1e-4; 4 (2 on CPU); off; 10 |
| `score_threshold`, `nms_iou` | rfdetr | 0.3, 0.7 (fixed: no tuning on the support) |
| variant, `top_k_exemplars` | owlv2 | B/16 on every device; 5 |
| `variant`, `resolution`, `epochs`, `learning_rate`, `batch_size`, `freeze_backbone`, `patience` | dfine | Medium on GPU, Nano on CPU; 640; 50 (20 on CPU); 2e-4 (backbone at a tenth); 4 (2 on CPU); off; 10 |
| `variant`, `resolution`, `epochs`, `learning_rate`, `batch_size`, `freeze_backbone`, `patience` | deimv2 | N; the size of the variant (320, 416, 640); 50 (20 on CPU); 2e-4 (backbone at a tenth); 4 (2 on CPU); off; 10 |
| `score_threshold`, `nms_iou` | dfine, deimv2 | 0.3, 0.7 (fixed: no tuning on the support) |

## Recommended family

| Device | Rule |
|---|---|
| GPU | under 30 instances per class: `det-matching-ntt` (SAM 2.1 small + DINOv2 ViT-B); from 30: `det-finetune-rfdetr` Base. If a region or anomaly model is current and the objects are blobs, `det-derived-regions` is offered first because it is free |
| CPU | `det-derived-regions` when possible; otherwise `det-finetune-rfdetr` Nano from 30 instances per class (time estimate shown); `det-matching-ntt` with tiny + ViT-S only as a background job |

## Continual learning

Matching: the exemplar set grows with every box; no training. Fine-tune: periodic with full replay; new classes
extend the head and need a new fine-tune. With `warm_start` on (the default of the `det-finetune-*` families), a training
starts from the weights of the current version when it is of the same family and variant and has the same classes;
otherwise it starts from the pretrained weights. The card records the version it started from (`warm_start`).

A fine-tuned detector is exported to ONNX from its version (`POST .../models/{n}/export`): `model.onnx` takes the
normalised image and gives `scores` (N, queries, classes) and `boxes` (N, queries, 4, relative cx, cy, w, h),
before the threshold; `model.json` gives the classes, the preprocessing, the score threshold, the IoU of the
suppression and the score from which a box is *Likely*. A family that finds by example has no ONNX export: its versions answer `family_not_exportable`, which names the
fine-tuning families.

## Evaluation

Measured by the core from standard prediction files, with the primary metric above, on the reference labels or the check set. mAP is computed with the COCO rules (101-point AP, IoU 0.5 and 0.5 to 0.95) and comes with a 95% group-bootstrap interval, recall and precision at the chosen score threshold, AP per class with its number of images and boxes, and "Not enough data" for a class with fewer than 10 reference boxes (the classes that have enough keep their numbers); precision only on the images whose reference lists every object, the precision-recall curve and the errors view (Extra box, Duplicate, Wrong class, Poor fit, Missed); a large reference is measured on a frozen subset of at most 300 images (details in [evaluation.md](evaluation.md#23-what-is-measured-now)). See [evaluation.md](evaluation.md) and [the family contract](README.md#2-family-contract).

On a small reference (about 20 images and 50 boxes) the interval of mAP50 is about ±0.15 wide, so two versions a
few labels apart often read "no clear difference", and a lower point estimate after more labels is within the
noise. Reserve more images to measure when the difference between versions matters.

## Measured through the application (#1084)

Penn-Fudan pedestrians, 170 images, 1 class (person): 60 images with 160 boxes labelled to learn, 110 images with 263 boxes kept as reference. Each family ran with its default parameters; the measure is the one the version card shows (mAP50 and mAP50-95 with their 95 % bootstrap intervals over 110 image groups, 1,000 resamples, recall and precision at the chosen threshold).

| Family | Variant | mAP50 (95 % interval) | mAP50-95 (95 % interval) | Recall | Precision |
|---|---|---|---|---|---|
| `det-finetune-rfdetr` | base | 0.980 (0.969-0.990) | 0.889 (0.869-0.912) | 0.996 | 0.751 |
| `det-finetune-dfine` | medium | 0.975 (0.964-0.989) | 0.887 (0.863-0.913) | 0.981 | 0.804 |
| `det-matching-owlv2` | base | 0.963 (0.945-0.979) | 0.842 (0.815-0.872) | 0.951 | 0.868 |
| `det-matching-ntt` | small ViT-B/14 | 0.764 (0.715-0.821) | 0.659 (0.611-0.723) | 0.818 | 0.749 |
| `det-derived-regions` | components, from a `sem-memory-dense` region version (ViT-B/14 at 672 px) | 0.604 (0.533-0.695) | 0.375 (0.316-0.442) | 0.669 | 0.537 |

Results and problems met: https://github.com/karemdm/continuous-learning/issues/1135. The two fine-tunes reach the same level (intervals overlap) with 60 labelled images. OWLv2 by example is close behind (0.963), a good first version before a fine-tune. NTT by example is clearly below the others on this data. Boxes derived from a region version need no box learning but stay well below the box families, although the region version itself reaches mIoU 0.793 on this project: the loss is in turning regions into one box per person. Its card says Likely is `unreachable`.
