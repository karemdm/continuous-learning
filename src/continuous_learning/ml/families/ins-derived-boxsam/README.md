# ins-derived-boxsam

Separate objects from the boxes of a detection version: SAM 2.1 takes each box as a prompt and returns the mask of
the object inside it. No network is trained; the class of every mask is the class of its box, because SAM alone does
not tell classes apart.

## Method

1. **Source.** The family reads the current detection version of the project (its `answers.json`: the boxes of every
   image it predicted). A class of the detection type counts when the segmentation type has a class of the same
   name. The version it was made from is recorded in its card (`source`: detection version, family, variant and
   licences); the licences of the detector are inherited.
2. **Prompt.** SAM 2.1 encodes the image once (or reads its cached embedding) and decodes each box as a prompt,
   with three candidate masks.
3. **Choice.** The candidates are tried by their predicted IoU. A mask is kept when at least 80% of its pixels lie
   inside the box (a mask that follows the object out of a loose box is not the object of that box). When no
   candidate qualifies, the box itself becomes the mask, with half the score.
4. **Score.** The score of a mask is the score of its box times the predicted IoU of the mask. The core applies
   `score_threshold` and the non-maximum suppression per class (`nms_iou`); `min_area` drops tiny masks.
5. **Levels and measure.** Images with masks calibrate *Likely* (nothing is trained on them); the card shows mask
   mAP50 with its interval and n on the reference masks.

A new current detection version makes this version out of date: it is marked in Models and a new version follows
the new source. The family cannot run without a current detection version.

## Variants

| Variant | SAM 2.1 | Default |
|---|---|---|
| `tiny` | Hiera-T | CPU |
| `small` | Hiera-S | GPU |
| `base_plus` | Hiera-B+ | |
| `large` | Hiera-L | |

## Sources and licence

- SAM 2.1: code and weights Apache-2.0, <https://github.com/facebookresearch/sam2>.
- The licence of the detection version the boxes come from is inherited into the card.
- This family: Apache-2.0.

## Limits

- The masks are as good as the boxes: a missed or loose box is not repaired.
- Touching objects whose boxes overlap can take each other's pixels; the review fixes them with the brush.
- Heavy per image (one SAM encode); on a CPU it runs as a background job with tiny.
