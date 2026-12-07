# det-finetune-dfine

Experimental (`maturity` in the manifest): offered under "More families", until it is compared with
`det-finetune-rfdetr` on the same reference images.

Fine-tuning for detection: a pretrained D-FINE detector (an HGNetV2 convolutional backbone, a hybrid encoder and
a DETR decoder that refines each box side as a distribution, no NMS of its own) gets new class heads, one output
per class, and is trained on every box of the project (full replay: each version learns from all the boxes a
person drew, corrected or confirmed; never from reference boxes). A second DETR family next to
`det-finetune-rfdetr`, with a convolutional backbone instead of a vision transformer and no YOLO code; the
Compare panel puts the two side by side on the same reference images. For about 30 boxes per class and more;
below that, `det-matching-ntt` finds objects by example without training.

| Variant | Input | Weights | Licence | Default on |
|---|---|---|---|---|
| `nano` | 640 px | `ustc-community/dfine-nano-coco`, COCO, pinned commit | Apache-2.0 | CPU |
| `small` | 640 px | `ustc-community/dfine-small-coco`, COCO, pinned commit | Apache-2.0 | |
| `medium` | 640 px | `ustc-community/dfine-medium-coco`, COCO, pinned commit | Apache-2.0 | CUDA, MPS |
| `large` | 640 px | `ustc-community/dfine-large-coco`, COCO, pinned commit | Apache-2.0 | |
| `xlarge` | 640 px | `ustc-community/dfine-xlarge-coco`, COCO, pinned commit | Apache-2.0 | |

Only the weights trained on COCO are offered; those pretrained on Objects365 (`*-obj365`, `*-obj2coco`) are
not, because the terms of that dataset do not clearly allow commercial use.

- **Split**: train / validation by the main class of each image and by near-duplicate group, seeded (the split
  of the core). The validation boxes only pick the best epoch (mAP50 at IoU 0.5) and calibrate the *Likely*
  level; the measure is on the reference boxes, apart.
- **Input**: the image squashed to the input side and scaled to [0, 1], without a mean and a standard deviation,
  as the authors trained it; `resolution` rounds to a multiple of 32.
- **Training**: the loss of the model (varifocal classification, L1 and generalised IoU on the boxes, the
  fine-grained localisation and self-distillation terms of D-FINE, Hungarian matching, denoising queries); AdamW
  with weight decay 1e-4, the backbone at a tenth of the learning rate (or frozen), gradients clipped to 0.1,
  batches accumulated to about 16 images, cosine schedule, random mirror; early stop after `patience` epochs
  without a better validation mAP50; the best epoch is kept. Images are decoded batch by batch, so the memory
  does not grow with the project.
- **Boxes**: the 100 best queries of each image, their best class and its sigmoid score; the core applies the
  score threshold and the suppression.
- **Levels**: *Likely* from the score, calibrated on the validation boxes with the rule of the detection
  families; every other box is *Uncertain*.
- **Classes**: a new class changes the heads, so it needs a new training of the whole family.
- **Warm start**: with `warm_start` on, a training starts from the current version when it has this variant
  and the same classes; otherwise from the pretrained weights.
- **Export**: ONNX, input `image` (N, 3, size, size), outputs `scores` (N, queries, classes) and `boxes`
  (N, queries, 4, relative cx, cy, w, h), checked against ONNX Runtime when it is installed.
- **Limits**: a training is long on CPU; one heavy job per device.

Worker: `ml/workers/det_finetune.py` (shared with `det-finetune-rfdetr`), network in `ml/workers/_dfine.py`
(the `DFineForObjectDetection` of `transformers`, extra `dfine`). Sources: "D-FINE: Redefine Regression Task in
DETRs as Fine-grained Distribution Refinement", 2024 (arXiv 2410.13842); https://github.com/Peterande/D-FINE;
https://huggingface.co/ustc-community/dfine-medium-coco.
