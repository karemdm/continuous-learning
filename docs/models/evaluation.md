# Evaluation

Continuous Learning learns from **few** labelled examples. Measuring how well it does needs labelled images that
the model never learned from. This page defines where those images come from, how their labels are kept apart
from the examples, what the product shows, and the rules that stop an evaluation from leaking.

**Status**: reference labels (2, 2.1) are built for the classification type: the labelled import keeps labels to
measure, Data shows and filters them, Label hides them, and a person's label on a reference image feeds the
agreement statistic. Near-duplicate groups by embedding (section 5) are computed by the embed job and used by the
labelled import. **Learn and suggest** measures the model it just learned on the reference (2.3).

In the screens the images that carry reference labels are called **images kept to measure** (pt: "imagens reservadas para medir"); "reference" names only their hidden labels.

## 1. Where the evaluation comes from

| Source | What it is | When | Strength | Weakness |
|---|---|---|---|---|
| **Reference** | Labels that came with an imported dataset and were kept **to measure**, not to teach | A labelled dataset was imported (folders, CSV, masks next to images) | Large, independent of the model, no extra work | Labels made by others, not reviewed here; can disagree with how this person labels |

Every number on screen says which images it used and how many: "macro-F1 0.81 (0.78 to 0.84), measured on
1,214 reference images". The verdict uses the reference when it is above the floor for the functionality, else it
says "Not enough data".

## 2. Reference labels in the data model

**Role, not provenance.** Provenance (`human`, `corrected`, `confirmed`, `accepted_batch`, `model`, `rejected`) says
who made a label and whether it teaches. A reference label is a different thing: an answer kept aside. It lives in
its own optional block of the label file, so `image_classes` and `objects` keep meaning "what this person's project
learns from":

```json
{
  "format_version": 2, "image_id": "a1b2c3d4e5f60718", "rev": 0, "state": "unlabeled",
  "image_classes": [], "objects": [],
  "reference": {"class": "c002", "source": "import", "at": "2026-12-01T10:00:00+00:00",
                "via": "measure_some", "seen_at": "2026-12-02T09:00:00+00:00"}
}
```

`via` is the choice of the import that kept it (`measure_some` or `measure_all`); `seen_at` is there only after a
person labelled the image. The block has the same place in the block of every annotation type; today the
classification type writes it.

- The support never reads `reference` (`derive_support` looks at the class of an entry only, and a rule test keeps
  it so). Writing a reference does not change `rev`. `label_hash` and `support_fp` ignore it. A file with a reference
  is format 2, so an older version refuses it instead of dropping the block; a file without one is byte for byte
  what a version without references writes.
- The image stays `unlabeled` for the person: it appears in "to label", in suggestions and in review like any other.
- Each image has a **role**, decided by one rule (`labeling/classes/summaries.py`, `role_of`) that Data, Curation
  and the reports all read: `taught` (learning learns from it, the same rule as learning, `filters.teaches`),
  `measure` (it has a reference that no person has seen: it is kept to measure), `in_progress` (work that does not
  teach: a bulk-accepted label, or objects that nobody marked complete) or `unlabeled`. The list of images filters by role (`role=taught|measure|in_progress|unlabeled`) and the label
  summary counts the references per class.
- **Hidden while labelling.** Label never receives the answer: the list of images tells that an image has a reference
  and gives its class only when asked (`show_reference`), which only the Data area does, after the person turns on
  "Reveal the reference answers" (off by default, so the person is not anchored by it).
- If the person labels an image that has a reference, both stay: the person's label teaches (support) and the image
  **leaves the reference evaluation for good** (`seen_at`; clearing the label does not bring it back). The pair feeds
  the statistic "your labels agree with the dataset's on 93% of 41 images" (`reference.paired` and `reference.agree`
  of the summary), which tells whether the reference measures the same thing the person labels. An image the person
  had already labelled when its reference arrived counts as seen from the start.
- "Use as examples" in the Data area (`POST .../labels/promote`) moves the reference of the selected images into
  `image_classes` as `human` with `via: import` and removes the block. It never replaces a label a person made. A
  reference of boxes moves the same way: its boxes become `human` boxes with `via: import`, `complete` comes along and
  the block is removed, so the dataset view reads them and the reference no longer measures the image. A
  label that an import sets from the dataset's own class (teaching) also moves the reference into the label, and an
  image already taught by an earlier import is not made a reference by a later one, so an image is never both.
- "Keep to measure" in the Data area (`POST .../labels/reserve`, body `{image_ids}` or `{percent}`) is the reverse
  for a person who labels by hand: the class of each image (or, for boxes, its boxes and the `complete` mark) moves into
  a reference with `via: measure_hand`, and the image stops teaching. `percent` (1 to 90) draws that share of each class
  at random among the labelled images that are not kept yet (for boxes an image counts for the rarest class it has),
  reproducibly from a seed of the project, takes near-duplicate groups whole (as the import does) and
  always leaves one image of each class as an example. An image
  without a label, or that already has a reference, is listed in `failed` with `not_reservable`. "Use as examples"
  undoes it.
- An example never turns into a reference silently.

### 2.1 What the labelled import asks

After the class mapping, one question: **"What are these labels for?"**

| Option | Effect | Default |
|---|---|---|
| **Teach from a few, keep the rest to measure** | N images per class (N in 1, 3, 5, 10, 20, 50; default 10) become examples (`human`, `via: import`); every other labelled image becomes reference. The N are drawn at random, stratified by class and spread over the import folders, from the seed of the project; the dialog shows the counts per class ("10 per class = 60 examples; 1,284 kept to measure") | **Yes** |
| **Keep all to measure** | Every label becomes reference; the person labels from zero and the model is measured against the dataset | |
| **Teach from all** | Every label is an example. The dialog says that measuring then needs images labelled later | |

The draw is reproducible and does not depend on the order of the files (an image is ranked by a hash of the seed and
its id), so importing the same dataset again keeps the same examples and the same references. The seed, the number
per class and the counts (taught, kept to measure) are in the result of the import. A class with fewer images than N
teaches with all of them. A class that would keep fewer than 13 images to measure (the floor of 10 plus a margin
for the near-copies the measure leaves out) teaches with fewer, never fewer than 5, when that lets it keep 10; the
preview names the classes that still keep fewer. The examples are spread over the import folders, but a near-duplicate group by embedding
(section 5) is drawn whole, as in a grouped split: all its images teach or all are kept to measure, because the
measure leaves out an image kept to measure whose group holds an example. Only the last group taken may be split,
when no whole group fits in what is left of the number. Embeddings come after an import, so the first import of a
dataset spreads over folders and knows no groups; an image already embedded in the project (an import into a
project whose images were embedded) is drawn with its near-duplicate group. Keeping a share to measure draws whole
groups the same way. Images without a class name are imported unlabelled. The choice
concerns the classes of the classification type; masks found next to the images are kept as masks as before. The
imports with boxes and with polygons and masks (COCO, YOLO or YOLO-seg, CVAT XML, mask PNG) ask the same question; an
image there teaches for every class it shows, the rarest classes are served first and each class gets its number of
examples when the import has them, so the most common class is never left short. The same margin applies there,
counted in the images that show a class: each holds at least one of its objects, so the floor of 10 objects is
kept too.

### 2.2 Learning curve

The Evaluate screen draws the **learning curve** of the versions that exist: the macro-F1 of each version on the
reference images (mAP50 for boxes, the image AUROC for the anomaly type), with its 95% interval as a band, against
the examples per class it learned from, so a person sees whether more examples still help. There is one line per
family; versions that learned from the same number of examples sit side by side. All versions are measured on the
reference images (each without the few that are near-copies of its own examples, section 4), so the points are
correlated: overlapping bands do not tell two versions apart, Compare (2.4) does. The curve is read from the
versions; nothing is simulated.

### 2.3 What is measured now

Each time `learn_and_suggest` or a fine-tuning (`ml_train`) finishes, the model is measured on the **reference images** (the ones with a reference
label that no person has labeled) and the numbers go into its card (`models/m<N>/card.json`, `measure`):

- accuracy, macro-F1 (primary) and balanced accuracy, each with a 95% interval; the recall, precision and F1 of each
  class with their interval and n (a class the model never answered has no precision); the share of answers that are Likely with their accuracy (the real precision of Likely, to compare with the 90% it
  aims at; the leave-one-out figure it was calibrated on is in `head.likely`), and how many are Don't know;
- the **confusion matrix** (the reference class in the rows, the answer in the columns) is kept in the measure as
  `confusion: {classes, counts}`; a card made before it was kept has none;
- the interval is a **group bootstrap**: the near-duplicate groups are resampled with replacement (1,000 times,
  seed 0), because copies of one picture are not independent evidence; the same predictions give the same interval;
- a reference image in the near-duplicate group (section 5) of an example the version learned from is **left out**
  before anything is counted, and the measure says how many (`similar_to_example`; Evaluate, Versions and the line
  under Learn show "N images kept to measure were left out: each is nearly the same as an example this version
  learned from"). The examples are the ones kept next to the card (`support.json`). Without near-duplicate groups
  (no embedding of the project yet) every image is its own group and nothing is left out;
- **when every draw gives the same number** the percentile interval has no width: with every answer right (or every
  one wrong) each resample is again all right, so "1.00 (1.00-1.00)" would read as certain while it only says that the
  draws had nothing to vary. Where the 95% percentile interval has no width, the interval is instead the **Wilson score
  interval** (95%) of the value as a share of the groups it is counted on: all the groups for accuracy, macro-F1 and
  balanced accuracy, the groups that hold images of the class for its recall. 30 of 30 right in 28 groups gives
  0.88 to 1.00; a class with 10 of 10 right in 10 groups gives 0.72 to 1.00 (the figure of
  [RESEARCH.md](../RESEARCH.md)). The estimate says so (`bound: "wilson"`) and Evaluate adds one sentence under the
  intervals. The app already uses Wilson bounds for the Likely level (classification.md); the interval keeps a sound
  coverage at 0 and 1 where the percentile bootstrap has none. For accuracy and recall it is the interval of a
  binomial share counted on independent groups (each group counted once, which is conservative when a group holds
  several images); macro-F1 and balanced accuracy are not shares, and the same bound is used for them as an
  approximation [Estimate]. An interval that has some width stays the percentile one;
- the floor is 10 reference images per class: with fewer in any class the measure says **Not enough data** and keeps
  only n and the per-class counts; a class the version learned but with no image kept to measure is listed at 0, so
  the version gets no headline number until some are kept; with no reference it says so;
- n always goes with the numbers: "Model m3: learned from 60 examples; measured on 1,284 reference images:
  accuracy 0.93 (0.92-0.95), macro-F1 0.91 (0.89-0.93)".

The reference never enters the support, and the images that a person labeled leave the reference (they become
examples), so learning again measures on what is left. A fine-tuned version is measured in the same way; its validation images (part of the examples) only
choose the best epoch and calibrate the levels, and their metrics are reported apart in the card, never as the
measure.

#### Detection

A detector is measured on the reference boxes (`ml/measure/boxes.py`, NumPy only, the same rules as above):

- **Matching and AP** follow the COCO evaluation (`ml/detection/box_matching.py`): per image and class the predictions are taken
  from the best score down and each takes the free reference box with the highest IoU if it reaches the threshold, so a
  box is matched once and a crowd of duplicates gives one hit and false positives; AP is the mean precision at 101
  recall points of the precision envelope. **mAP50** (primary) is the mean over classes at IoU 0.5; **mAP50-95** also
  averages the thresholds 0.50, 0.55 ... 0.95. At most 100 predictions per image and class count.
- **Recall and precision** are given at one score threshold (IoU 0.5), for all boxes together and per class, each with
  its interval.
- The interval is the same **group bootstrap** (1,000 resamples, seed 0). The AP of a small sample is a little high
  (its precision envelope keeps the best precision it sees), so the interval shows how much the value moves from
  sample to sample. Where every draw gives the same number (every box found and no false positive, for example) the
  interval is the Wilson interval on the groups the number is counted on, as for classification: the groups with
  reference boxes (of the class, for a row), and for precision the groups of complete images where the model drew a
  box [Estimate for AP, which is not a share].
- The floor is 10 reference **boxes** per class: with fewer in any class the measure says **Not enough data** and gives
  no mAP (a mean over classes with one class not measured is not mAP); the classes that have enough keep their AP50,
  mAP50-95, recall and precision, and the others only their counts.
- **Precision** counts only the images whose reference lists every object (`complete`): elsewhere a box the model found
  may be a real object nobody drew. The measure says on how many images it was counted, and gives no precision without
  any. Recall uses every image.
- `small_sample` is set when a class has fewer than 30 reference boxes or the reference fewer than 100 [Estimate]: the
  screen then says that the value tends to read a little high and that the range counts more. The value is not
  corrected.
- The **precision-recall curve** at IoU 0.5 (101 recall points, the precision envelope) is kept on the card, counted on
  the complete images, with the saved threshold marked by the screen.
- A large reference is always measured on the **frozen, stratified subset** of at most 300 images: the images are
  picked by a hash of their id, so the same reference gives the same subset in any order, and every class keeps its
  share (a rare class keeps at least one image). The measure says how many images it was capped from (`subset`:
  `total`, `used`, `cap`). A training picks the subset among the reference images it answered; Measure again picks it
  among the reference images before the version predicts, and predicts only those ([Measure again](#measure-again)).
- n is always given as images and boxes, with the reference as the source.
- For the "false positives and misses" view the measure also gives, for every image, its matches (with IoU),
  the predictions without a reference box and the reference boxes without a prediction, at IoU 0.5 and the score
  threshold. `ml/detection/box_errors.py` gives every box that is not a match one kind: **Duplicate** (a second box on a matched
  object, IoU 0.5 or more), **Wrong class** (over a free reference box of another class, IoU 0.5 or more), **Poor fit**
  (over a free reference box of its class, IoU 0.1 to 0.5), **Extra box** (any other box, only on an image whose
  reference lists every object) and **Missed** (a reference box left). `GET .../models/{n}/errors` works them out on
  demand from the answers of the version and the frozen subset, never under the saved threshold, and writes nothing.

#### Instance segmentation

An instance segmentation model is measured on the reference masks (`ml/measure/masks.py`, NumPy only, the same rules as
detection):

- **Matching and AP** are those of boxes with the IoU of the pixels (`ml/segmentation/mask_matching.py`): per image and class the
  predictions are taken from the best score down (at most 100) and each takes the free reference mask with the highest
  mask IoU if it reaches 0.5, so a mask is matched once. **Mask mAP50** (primary) is the mean over classes of the AP
  (101 recall points, the precision envelope). Every reference mask is one object; there are no crowd regions.
- **Recall and precision** are given at one score threshold (IoU 0.5), all masks together and per class, each with its
  interval; precision counts only the images whose reference lists every object.
- The interval is the same seeded **group bootstrap** (the Wilson interval on the groups where every draw gives the
  same number, as for boxes), the floor is 10 reference **masks** per class (below it: **Not enough data**, no mAP;
  a class the version learned with no reference mask is listed at 0, as for boxes), and n is given as images and
  masks.
- A large reference is measured on the same **frozen, stratified subset** of at most 300 images. The images are read
  **one at a time**, so only the masks of one image are in memory.
- For the "worst images" view the measure gives, for every image, its **IoU** (the mean over its reference masks of the
  best IoU with a prediction of the class that passes the score threshold, 0 for a missed object), its matches, its
  false positives and its misses, with the images listed from the worst.

#### Semantic segmentation

The measure follows the **output of the model**, not the type of the project: a model that answers `instance_masks` is
measured as above, one that answers `region_probs` is measured on regions (`ml/measure/regions.py`, NumPy only). A
project of objects (polygons and masks) gives the reference of regions as the union of the objects of each class
(`reference_from_objects`; where two classes overlap, the later class takes the pixel).

- The answer becomes a **class map**: the argmax of the probabilities, or background where the best probability is under
  the threshold. Only the confusion matrix of each image is kept, so images are streamed and memory does not grow with
  their number.
- **Per-class IoU** is `tp / (tp + fp + fn)` and **Dice** `2 tp / (2 tp + fp + fn)` over all the pixels of the evaluation.
  **mIoU** (primary) and **mean Dice** are means over classes; a class with no pixel in the reference or in the answer is
  left out of the mean. **Pixel accuracy** (background included) is secondary: a large background makes it high.
- On an image whose reference is not complete, its background pixels are ignored (the model may have found a real region
  nobody drew); the measure says on how many images the background counted.
- The interval is the seeded **group bootstrap** (the Wilson interval on the groups where every draw gives the same
  number: the groups of the images that show the class for its IoU and Dice, all the groups for the means); the
  floor is 10 reference **images** that show the class (below it:
  **Not enough data**, no mIoU; the classes that have enough keep their IoU and Dice); n is images and pixels.
  Diffuse borders give a modest IoU even between people, so the interval and n always show.
- The same measure with the class map of a person as the answer gives the **agreement** of a person with the reference.
- For the views, every image has its IoU and its true positive, false positive and false negative pixels per class (worst
  first), and `agreement_map` gives the pixels of the overlay of the answer over the reference (same class, only in the
  answer, only in the reference, wrong class).

**Where the measure of a segmentation version comes from.** A training measures the reference images still in the
evaluation on the predictions its worker wrote for them (`ml/segmentation/measure.py`): the card has `measure` (mask mAP50
for `instance_masks`, mIoU for `region_probs`, with `output` and `without_answer`, the reference images the worker did
not answer), and next to the card the version keeps the views of the worst images (`measure_views.json`, without
pixels) and, for regions, the class map it predicted for each measured image (one 8-bit PNG each). `GET
.../models/{n}/measure/images` pages the worst images, and `GET .../models/{n}/measure/images/{image_id}/overlay`
gives a PNG with the codes of `agreement_map`, worked out against the reference of the moment it is asked for; both
are read only.

#### Measure again

**Measure again** (`POST .../models/{n}/measure`, the job `ml_measure`) measures a version of boxes, polygons or masks
on the reference images still in the evaluation now, without the near-copies of its examples (section 4); the new
measure replaces the one shown (the card keeps its own).
It predicts only to measure, so it first chooses the images it will measure: on a large reference, the same frozen,
stratified subset of at most 300 images (`choose_subset`), worked out from the ids and the reference classes alone.
The worker is asked for those images only and the job's progress counts them; the measure takes them as they are,
without choosing again, and records the same `subset` as a training would (`total` the reference images, `used`,
`cap`). A training predicts every image nobody labelled anyway, for its suggestions, and picks the subset among the
images it answered: the two choices are the same images unless the worker could not read a reference image. Then
Measure again keeps that image in `total` and, when it falls in the subset, counts it in `without_answer` (a training
leaves it out of `total` and picks its subset among the others). A job that resumes after a restart chooses the same
images, so it keeps the files it had written. For boxes, the answers of the measured images are refreshed, and the
errors view, which makes the same pick, shows those images.

### 2.4 Comparing two versions

Every version keeps what it answered for every image nobody labelled when it was made (`answers.json`), so any
two versions of a type, whatever their families, can be compared on **the same images**:
`GET .../models/compare?a=&b=` takes the reference images that are still in the evaluation and that both answered,
without the ones in the near-duplicate group of an example of **either** version (both are judged on the same images;
the answer counts them in `similar_to_example` and Compare says so). A version made before its examples were kept
next to its card leaves out nothing for its side.

- **Paired group bootstrap.** The near-duplicate groups are resampled with replacement (1,000 times, seed 0), the
  same draw for both versions, and the macro-F1 of each is computed on every resample; the 95% interval of the
  difference B - A gives the verdict: **Better** (the whole interval above 0), **Worse** (below 0), **No clear
  difference** (it contains 0).
- **Exact McNemar confirmation.** On the images only one version got right (`discordant`: `b_only`, `a_only`) the
  exact two-sided McNemar test gives a p-value, shown with the verdict as a confirmation. Better also needs at least 6
  such images in favour of B (Worse as many in favour of A); otherwise the verdict is No clear difference with
  `blocked`.
- **Not enough data** when a class has fewer than 10 common reference images; the macro-F1 and accuracy of each
  version on the common images are still given, with `n` and the number of groups.
- A version made before the answers were kept cannot be compared (`models_not_comparable`).
- The verdict never promotes anything: a person makes a version current.

**Boxes** (`ml/measure/compare_boxes.py`). The same verdict on **mAP50** (IoU 0.5 only):

- Each version is read from the boxes its measure scored (`measure_boxes.json`, before the score threshold), never
  from its answers, which keep only the boxes from the threshold on: its mAP50 and recall are the ones of Measure. A
  version measured before these boxes were kept cannot be compared until it is measured again (`models_not_comparable`,
  reason `measure_not_kept`).

- The common images are capped to the frozen, stratified subset of the measure (at most 300, picked by a hash of the
  id); the result says on how many of the common images it was computed (`subset`).
- Only the classes known to both versions count; a class one version never had is listed apart (`only_in`, "New in
  m4"), never as an AP of 0 for the other. A class a version knows but never predicts is a valid 0.
- One draw of the groups is shared by both versions; the per-class differences come from the same draws and are not
  adjusted for looking at many classes (`worse_on` lists a class only when its whole interval is below 0).
- **Not enough data** when a class has fewer than 10 common reference boxes. **Approximate** with fewer than 30
  images or groups (the percentile bootstrap is then optimistic); `groups_computed` says whether the near-duplicate
  groups exist (without them each image is its own group and the range may be too narrow).
- **Discordant boxes.** Better also needs at least 6 reference boxes found by B and not by A at their saved score
  thresholds (Worse as many the other way); otherwise the verdict is No clear difference with `blocked`.
- **Recall** at the saved threshold of each version, with a paired interval of its difference, is shown under the
  verdict and never decides it. mAP50-95 is not compared (it stays per version in Measure).
- The range covers the choice of the reference images, not the variation of training or the choice of the
  threshold. No clear difference is not the same.
- The result is kept in `models/compare/<a>-<b>.json` (disposable) under a key of the labels of the evaluation, the
  scored boxes and cards of both versions and the groups; without it, the light job `ml_compare` computes it and the route
  answers 202 with the job when it does not end within 2 s.

**Segmentation** (`ml/measure/compare_segment.py`). The same paired group bootstrap, chosen by the output of the two
versions, which must be the same (`models_not_comparable`, reason `different_output`, otherwise):

- **Separate objects** (`instance_masks`): the difference of the **mask mAP50** (mask IoU 0.5). A version keeps with
  its measure the score of each prediction and the reference mask it was matched to (`measure_matches.json`), so the
  comparison reads no mask. The common images are those both versions were measured on and that are still kept to
  measure; an image whose reference masks changed between the two measures is left out (`reference_changed`). Better
  also needs at least 6 reference masks found by B and not by A at their saved score thresholds (Worse as many the
  other way), otherwise No clear difference with `blocked`. The recall at the saved thresholds is shown with a paired
  interval and never decides.
- **Class of each pixel** (`region_probs`): the difference of the **mIoU**. The class map each version predicted for
  its measured images (`measure_maps/`) is compared with the reference as it is when the comparison is asked; the
  pixels of each class are counted per image and the images are resampled by group.
- Only the classes known to both versions count (`only_in` lists the others). **Not enough data** when a class has
  fewer than 10 common reference masks (objects) or common images that show it (regions); a class at or above the
  floor keeps its own difference, not adjusted for looking at many classes. **Approximate** with fewer than 30 images
  or groups.
- A version measured before it kept these files cannot be compared (`answers_not_kept`); Measure again makes it
  comparable. Nothing is written and no version becomes current.


## 3. What is shown, and where

| Area | What |
|---|---|
| **Data** | Import choice (2.1); "Reference" chip, filter and counts per class; "Use as examples" / "Keep as reference" |
| **Learn** | One line under the button: the latest measure with n and interval |
| **Evaluate, Measure section** | n; primary metric with 95% interval; per-class table (metric, n, interval; classes below the floor marked "Not enough data"); functionality-specific view (below); the learning curve of the versions (2.2); agreement person vs reference |
| **Models, Versions (Compare)** | Two versions on the same reference images: the paired verdict (2.4) |
| **Models, Versions (timeline and verdict)** | Versions in order |

| Functionality | Primary | Also shown | Functionality view |
|---|---|---|---|
| Classification | macro-F1 | balanced accuracy, per-class recall, precision and F1, coverage vs accuracy of "Don't know" | confusion matrix with links to the images of each cell |
| Detection | mAP50 | mAP50-95, recall at the chosen score threshold, per class | false positives and misses, side by side with the reference boxes |
| Instance segmentation | mask mAP50 | per class | worst images by mask IoU |
| Semantic segmentation | mIoU | Dice, per-class IoU | overlay of predicted and reference regions, worst images first |
| Anomaly | defects found and Normal images flagged at the threshold, each with its 95% Wilson interval (Evaluate leads with them; the image AUROC, "how well it ranks", is in the details) | image AUROC, AUPRO at FPR 30% and pixel AUROC (only with reference masks), F1 at the chosen threshold, share of right answers among Likely normal and Likely abnormal ([anomaly.md](anomaly.md)) | score distribution of normal vs defective, the threshold on it |

Floors (see [RESEARCH.md](../RESEARCH.md)) apply to the reference. A large reference of detection or segmentation is
always capped to a frozen, stratified evaluation subset of at most 300 images, and Measure again predicts only the
images of that subset ([Measure again](#measure-again)).

## 4. Leakage rules

| Rule | Why |
|---|---|
| One image has one role in an evaluation: **support** or **reference**. A person's label (support) wins over the reference | The same image cannot teach and grade |
| **Groups, not images.** Support and reference never share a near-duplicate group; a reference image in a group that has a support image is left out of the measure (and counted as "left out: similar to an example", `similar_to_example`). It applies to every type (classes, boxes, polygons and masks, anomaly), to the measure a learning makes, to Measure again and the errors view, and to Compare (with the examples of both versions) | Near-duplicates inflate any metric |
| Groups for evaluation are the **near-duplicate groups by embedding** (images whose cosines are all at least 0.95, two by two, section 5), computed by the `embed` job. The import folder is **not** used as the group when the dataset's folders are its classes (class folders would put every image of a class in one group and exclude the whole reference). | Folder = class is the usual layout of labelled datasets (Magnetic Tile: `MT_Blowhole/Imgs`) |
| Exact duplicates are one image already (same bytes, one id); the same file under two classes keeps the first class and is reported as a conflict | |
| A person can still label any image by hand; if it was in the reference it leaves it and becomes an example | Honest, without forbidding work |
| Head, lambda, threshold, "risk" slider and family parameters are tuned only by leave-one-out on the support; never on the reference | The evaluation stays blind |
| The reference answer is never shown in Label or Review; looking at it in Data is recorded | Anchoring |
| Public datasets may have been seen by a pretrained backbone during its pre-training; the app cannot check this and the help text says so | Numbers on public data can be optimistic [Estimate] |

## 5. Near-duplicate groups in practice

The `embed` job (see [classification.md](classification.md#backbone-and-embeddings)) ends by grouping the images of
the project: two images are near-duplicates when the cosine of their DINOv2 embeddings is at least the threshold,
and a group holds images that are near-duplicates two by two. The images joined by the relation (its connected
components) are split so: in the order of their ids, each image joins the first group where it is alike every
image, else starts one. A chain of images, each a little like the next, is therefore not one group: on a project
of the Magnetic Tile and KolektorSDD images, the connected components at 0.95 held 101 different commutator
parts in one "group"; split two by two, the largest group has 5 images. Every embedded image has a group (most
groups have one image); the group id is the smallest image id of the group. `GET /api/projects/{id}/ml/groups`
gives the group of each image and `GET .../ml/embeddings` the summary.

**How the threshold (0.95) was chosen.** On the Magnetic Tile dataset (1,344 images in 6 class folders, DINOv2
ViT-S/14 CLS at 224 px), with the classes read from the folders only for the analysis (the largest group in
brackets is the one of the connected components, before the split):

| Cosine threshold | Groups | Largest group | Images alone | Groups mixing two classes |
|---|---|---|---|---|
| 0.92 | 679 | 8 (461) | 281 | 22 |
| 0.93 | 766 | 7 (255) | 384 | 12 |
| 0.94 | 855 | 6 (73) | 510 | 6 |
| **0.95** | **971** | **5 (24)** | **683** | **4** |
| 0.96 | 1,099 | 5 (12) | 891 | 4 |
| 0.97 | 1,202 | 3 (5) | 1,074 | 4 |

- Below 0.94 the images of the plain, defect-free texture (`MT_Free`, 952 images) are alike enough that groups
  start to mix classes (22 groups at 0.92). At 0.95, 661 images share their group with at least one other.
- The file names of the dataset (`exp1_num_338856`, `exp2_num_338872`...) suggest several exposures of the same
  tile with numbers a few apart; the dataset's README does not say so [Estimate]. Treating pairs whose numbers are
  at most 40 apart as the same tile (1,699 pairs), their cosine has a median of 0.92, so at 0.95 the groups put
  about one pair in six together (one in three with the connected components, which also joined different
  images): the closest copies, not every exposure. The groups therefore reduce leakage; they do not remove it,
  and a measure on this dataset stays somewhat optimistic.
- The nearest neighbour of an image has the same class in 97.5% of the images, so the embedding separates the
  classes well enough for the memory families.

Another backbone, variant or size changes the distribution of cosines; the threshold is a parameter of the embed
job (`threshold`, 0.5 to 1.0) and is recorded in `groups.json` with the extractor fingerprint.
