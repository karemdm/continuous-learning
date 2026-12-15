# det-finetune-deimv2

Experimental (`maturity` in the manifest): offered under "More families", until it is compared with
`det-finetune-dfine` on the same reference images.

Fine-tuning for detection: a pretrained DEIMv2 detector (an HGNetv2 convolutional backbone, a light encoder and a
DETR decoder that refines each box side as a distribution, no NMS of its own) gets new class heads, one output
per class, and is trained on every box of the project (full replay: each version learns from all the boxes a
person drew, corrected or confirmed; never from reference boxes). It is the same lineage as
`det-finetune-dfine`, in smaller sizes: from 0.5 M parameters (Atto) to 3.6 M (N), which a CPU can fine-tune.
For about 30 boxes per class and more; below that, `det-matching-ntt` finds objects by example without training.

| Variant | Input | Parameters | Weights | Default on |
|---|---|---|---|---|
| `atto` | 320 px | 0.5 M | `Intellindust/DEIMv2_HGNetv2_ATTO_COCO`, COCO, pinned commit | |
| `femto` | 416 px | 1.0 M | `Intellindust/DEIMv2_HGNetv2_FEMTO_COCO`, COCO, pinned commit | |
| `pico` | 640 px | 1.5 M | `Intellindust/DEIMv2_HGNetv2_PICO_COCO`, COCO, pinned commit | |
| `n` | 640 px | 3.6 M | `Intellindust/DEIMv2_HGNetv2_N_COCO`, COCO, pinned commit | every device |

**Licence**: the DEIMv2 License, for the code and the weights: research and other non-commercial use only
(`licence.kind` is `research_only`; the card of every version records it). Neither is shipped with the
application: the model code is downloaded unchanged from the repository of the authors at a pinned commit, each
file checked by its SHA-256 (the `code` block of `ml/components/deimv2.json`), with one `model.safetensors` per
variant (the backbone inside), once, after the person accepts the licence in the consent dialog (or with
`--download` on the command line).
The sizes with a DINOv3-based backbone (S and larger) are not offered.

- **Split**: train / validation by the main class of each image and by near-duplicate group, seeded (the split
  of the core). The validation boxes only pick the best epoch (mAP50 at IoU 0.5) and calibrate the *Likely*
  level; the measure is on the reference boxes, apart.
- **Input**: the image squashed to the input side and scaled to [0, 1], without a mean and a standard deviation,
  as the authors trained it; `resolution` rounds to a multiple of 32.
- **Training**: the loss of the model (matching-aware focal classification, L1 and generalised IoU on the boxes,
  the fine-grained localisation and self-distillation terms, Hungarian matching, denoising queries); AdamW with
  weight decay 1e-4, the backbone at a tenth of the learning rate (or frozen), its batch-norm statistics kept,
  gradients clipped to 0.1, batches accumulated to about 16 images, cosine schedule, random mirror; early stop
  after `patience` epochs without a better validation mAP50; the best epoch is kept. Images are decoded batch by
  batch, so the memory does not grow with the project.
- **Boxes**: the 100 best queries of each image, their best class and its sigmoid score; the core applies the
  score threshold and the suppression.
- **Levels**: *Likely* from the score, calibrated on the validation boxes with the rule of the detection
  families; every other box is *Uncertain*.
- **Classes**: a new class changes the heads, so it needs a new training of the whole family.
- **Warm start**: with `warm_start` on, a training starts from the current version when it has this variant
  and the same classes; otherwise from the pretrained weights.
- **Export**: ONNX, input `image` (N, 3, size, size), outputs `scores` (N, queries, classes) and `boxes`
  (N, queries, 4, relative cx, cy, w, h), checked against ONNX Runtime when it is installed.
- **Limits**: one heavy job per device.

Worker: `ml/workers/det_finetune.py` (shared with the other DETR families), network in `ml/workers/_deimv2.py`
over the model code of the authors vendored in `ml/workers/deimv2/` (with its licence and notice; extra
`deimv2`). Sources: "Real-Time Object Detection Meets DINOv3", 2025 (arXiv 2509.20787);
https://github.com/Intellindust-AI-Lab/DEIMv2; https://huggingface.co/Intellindust.
