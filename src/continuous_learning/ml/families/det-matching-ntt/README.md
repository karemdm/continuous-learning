# det-matching-ntt

Detection by example, without training: SAM 2.1 automatic masks give the candidate regions and DINOv2 compares
each region with the boxes a person drew. In the style of No-Time-to-Train (Espinosa et al., 2025); this is an
own implementation, not their code.

## Method

1. **Regions.** SAM 2.1 encodes the image once; a grid of `points_per_side` points (32 by default, 16 on a CPU) is decoded into
   masks, filtered by predicted IoU and stability and suppressed (`workers/_sam_masks.py`).
2. **Embeddings.** DINOv2 runs once on the image at 448 px (a 32 x 32 grid of patch tokens); a region is the mean
   of the tokens under its mask, L2-normalised.
3. **Exemplars.** Every support box is decoded by SAM with the box as prompt and pooled the same way. The exemplar
   set grows with every box; nothing is trained.
4. **Negatives.** Regions of images marked complete that overlap no box (IoU under 0.3), except the doubtful
   ones: a region at least as close to an exemplar as the exemplars are to each other (the median of their
   nearest-neighbour cosine) is most likely an object nobody drew, so it is left out. One image marked complete
   (or "No object") with an object left unboxed cannot push every score down.
5. **Score.** For each region, the mean of its `top_k_exemplars` best cosine similarities to the exemplars of each
   class, against the same for the negatives (0.5 without negatives), through a softmax with temperature 0.05:
   a score from 0 to 1 for its best class. One region gives one box.
6. **Guided regions.** The automatic masks of an image never change, so an object they did not cut could never be
   suggested, by any version. Every predicted image also gets the masks of SAM prompted at the 8 patches that look
   most like the exemplars (at least 3 patches apart; of the three masks of a prompt, the most alike), scored like
   the others. Each new example can so point to objects the earlier versions missed. They depend on the exemplars,
   so they are not cached.
7. **Tuning.** `score_threshold` and `nms_iou` at `auto` are chosen on the support, one image left out at a time
   (best F1 at IoU 0.5); the reference images are never used.
8. **Levels.** The support boxes scored with that image left out are written to `support.boxes.jsonl`; the core
   calibrates *Likely* on them together with the validation boxes, so a few support images can still back a
   Likely level when the boxes are precise enough. Only the images marked complete (and the classes marked
   absent) count, where a wrong box would be seen too.

The automatic regions of each image are cached per SAM variant, points and DINOv2 variant, so adding boxes only
scores them again; the guided regions are found again at each run. The artefact is `weights/references.json` (classes, counts, tuned values) and `weights/references.npz`
(exemplar and negative embeddings).

## Variants

| Variant | SAM 2.1 | DINOv2 | Default |
|---|---|---|---|
| `tiny-vits14` | Hiera-T | ViT-S/14 | CPU |
| `small-vitb14` | Hiera-S | ViT-B/14 | GPU |
| `base_plus-vitb14` | Hiera-B+ | ViT-B/14 | |
| `large-vitb14` | Hiera-L | ViT-B/14 | |

## Sources and licence

- Method: Espinosa et al., "No Time to Train! Training-Free Reference-Based Instance Segmentation", 2025
  (36.8 nAP on COCO 30-shot and 22.4 on CD-FSOD with SAM 2 large and DINOv2 large, as reported).
- SAM 2.1: code and weights Apache-2.0, <https://github.com/facebookresearch/sam2>.
- DINOv2: code and weights Apache-2.0, <https://github.com/facebookresearch/dinov2>.
- This family: Apache-2.0.

## Limits

- A labelling accelerator: weak outside common objects (CD-FSOD is far below COCO), and objects SAM does not cut
  as one region (crowds, touching parts) are missed or merged.
- Heavy per image (a SAM encode, a grid decode and a DINOv2 pass): recommended on a GPU under about 30 boxes per
  class; on a CPU only as a background job with tiny + ViT-S.
- `export` is partial: the references and the two components, not one ONNX file.
