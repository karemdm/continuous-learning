# det-derived-regions

Boxes from the maps of a region or an anomaly model, without a new network. A project that already has a version
of a region family (`sem-*`, segmentation type) or of an anomaly family (`ano-*`) can offer boxes for its blobs:
every connected piece of a class becomes a box. Experimental: it is as good as the regions it rests on, and a box covers a blob, not an object that is
many pieces or a piece shared by two objects.

## Method

1. **Source.** The current version of the segmentation type, or else its newest version of a region family; when
   there is none (or the parameter `source` is `anomaly`) the current version of the anomaly type, or else its
   newest one with a threshold. The version of boxes records it (`source`: version, family, variant and the class map) and inherits its
   licences.
2. **Classes.** A class of the boxes is derived from the region class of the same name (ignoring case), or, for
   an anomaly version, from the defect class of the same name (never the class Normal); a class with no namesake
   gets no box.
3. **Maps.** The source family predicts the images; its probability plane of each mapped class (for an anomaly
   version, its patch map on the scale of its score map, 0.5 at its threshold) is cut at
   `region_threshold`, optionally cleaned (`morphology`: opening drops specks, closing fills small gaps) and
   its 4-connected components are labelled.
4. **Boxes.** A component covering less than `min_area` of the image (0.1% by default) is left out, and, for an
   anomaly map, one smaller than `min_relative_area` (15% by default) of the largest component of the image; each other
   one gives the box around it, scored with the mean probability of its cells. `score_threshold` and
   `nms_iou` apply as in any detection family.
5. **Levels and measure.** As the other detection families: the Likely level from the dataset images, the
   mAP50 with its interval and its n on the reference boxes.

Nothing is learned: a version is the source it followed and the parameters. Predict again follows the same
source version, so two predictions of an image agree.

## Stale

When the segmentation type has a newer source version than the one recorded, the version of boxes is marked
stale. Nothing changes by itself: learn again to follow the new source, and make a version current as usual.

## Sources and licence

- Method: connected components of a thresholded map (standard image analysis); own implementation, NumPy.
- This family: Apache-2.0; the licences of the source version are carried by the version of boxes.

## Limits

- Needs a version of a region family with a class of the same name as a class of the boxes.
- One box per connected piece: two touching objects give one box.
- The boxes are as sharp as the grid of the source (a patch grid is coarse).

Worker: `ml/workers/derived_regions.py`, components in `ml/workers/_derived.py`.
