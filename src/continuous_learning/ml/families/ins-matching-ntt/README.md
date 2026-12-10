# ins-matching-ntt

Instances by example, without training: SAM 2.1 automatic masks give the candidate regions, DINOv2 compares each
region with the masks a person drew, and the mask of each region that matches a class is the suggestion. It is
the method of `det-matching-ntt` with the masks kept: the worker is shared (`workers/det_matching.py`, extended
by `workers/ins_matching_ntt.py`), not copied.

## Method

1. **Regions.** As in detection: a grid of `points_per_side` points is decoded by SAM 2.1 into masks, filtered
   and suppressed; each mask is a region with the mean of the DINOv2 tokens under it.
2. **Exemplars.** Every object a person drew as a mask (a polygon is painted into a mask first) is an exemplar:
   the tokens under its pixels are pooled directly. An object given as a box is decoded by SAM with the box as
   prompt. The exemplar set grows with every mask; nothing is trained.
3. **Negatives, score, guided regions.** As in detection: regions of images marked complete that touch no
   object are negatives (the doubtful ones left out), the score is the mean of the best similarities to the
   exemplars of a class against the negatives, and the masks SAM gives at the patches most like the exemplars
   are scored too.
4. **Output.** One mask per region that has a class (best 200 per image); the core applies `score_threshold`
   and the non-maximum suppression per class by mask IoU (`nms_iou`), and calibrates *Likely* on the validation
   images and on the support images, each scored without its own exemplars and negatives
   (`support.instances/`). The regions are not cached (the cache of detection holds boxes only); the SAM
   embeddings of the support images are.
5. **Tuning.** The tuned values of detection are computed on boxes; here `score_threshold` and `nms_iou` are
   plain numbers.

## Variants

| Variant | SAM 2.1 | DINOv2 | Default |
|---|---|---|---|
| `tiny-vits14` | Hiera-T | ViT-S/14 | CPU |
| `small-vitb14` | Hiera-S | ViT-B/14 | GPU |
| `base_plus-vitb14` | Hiera-B+ | ViT-B/14 | |
| `large-vitb14` | Hiera-L | ViT-B/14 | |

## Sources and licence

- Method: Espinosa et al., "No Time to Train! Training-Free Reference-Based Instance Segmentation", 2025.
- SAM 2.1 and DINOv2: code and weights Apache-2.0.
- This family: Apache-2.0.

## Limits

- A labelling accelerator: weak outside common objects, and objects SAM does not cut as one region are missed or
  merged. Class identity comes from the matching, never from SAM.
- Heavy per image; on a CPU only as a background job with tiny + ViT-S.
