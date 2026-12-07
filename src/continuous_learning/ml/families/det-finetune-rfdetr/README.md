# det-finetune-rfdetr

Experimental (`maturity` in the manifest): offered under "More families", until it is compared with
`det-matching-ntt` on the same reference boxes.

Fine-tuning for detection: a pretrained RF-DETR detector (a DINOv2 backbone with windowed attention, a
deformable-attention decoder, no NMS of its own) gets new class heads, one output per class (each started from
the pretrained class that scores its boxes highest on a few training images), and is trained on every box of
the project (full replay: each version learns from all the boxes a person drew, corrected or confirmed; never
from reference boxes). For about 30 boxes per class and more; below that, `det-matching-ntt` finds objects by
example without training.

| Variant | Input | Weights | Licence | Default on |
|---|---|---|---|---|
| `nano` | 384 px | `Roboflow/rf-detr-nano`, COCO, pinned commit | Apache-2.0 | CPU |
| `small` | 512 px | `Roboflow/rf-detr-small`, COCO, pinned commit | Apache-2.0 | |
| `medium` | 576 px | `Roboflow/rf-detr-medium`, COCO, pinned commit | Apache-2.0 | |
| `base` | 560 px | `Roboflow/rf-detr-base`, COCO, pinned commit | Apache-2.0 | CUDA, MPS |
| `large` | 704 px | `Roboflow/rf-detr-large`, COCO, pinned commit | Apache-2.0 | |

XL and 2XL are under the Roboflow Platform Model License (PML 1.0) and are not offered.

- **Split**: train / validation by the main class of each image and by near-duplicate group, seeded (the split
  of the core). The validation boxes only pick the best epoch (mAP50 at IoU 0.5) and calibrate the *Likely*
  level; the measure is on the reference boxes, apart.
- **Training**: the loss of the model (focal classification, L1 and generalised IoU on the boxes, Hungarian
  matching); AdamW with weight decay 1e-4, the backbone at 1.5 times the learning rate with the layer-wise
  decay of the authors (each ViT block at 0.8 times the rate of the next, the patch and position embeddings
  the lowest) or frozen, gradients clipped to 0.1, batches accumulated to about 16 images, cosine schedule,
  random mirror; early stop after `patience` epochs without a better validation mAP50; the best epoch is kept.
  Images are decoded batch by batch, so the memory does not grow with the project.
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

Worker: `ml/workers/det_finetune.py`, network in `ml/workers/_rfdetr.py` (the `RfDetrForObjectDetection` of
`transformers`, extra `rfdetr`). Sources: "RF-DETR: Neural Architecture Search for Real-Time Detection
Transformers", 2025 (arXiv 2511.09554); https://github.com/roboflow/rf-detr;
https://huggingface.co/Roboflow/rf-detr-base.
